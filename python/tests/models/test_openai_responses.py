import json
from io import BytesIO
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import sleep

import pytest

from rag_agentic.models.api import (
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    Tool,
    ThinkingLevelMap,
)
from rag_agentic.models.endpoint import Endpoint, bearer_auth
from rag_agentic.models.protocols.openai_responses import (
    OpenAIResponsesSettings,
    build_request_body,
    output_limit,
    parse_response,
    process_stream,
)
from rag_agentic.models.protocols.openai_responses_client import OpenAIResponsesClient
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.stream import ResponseType


class LocalAPI:
    def __init__(self, handler):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        set_ssrf_whitelist_from_raw("127.0.0.1")

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def test_output_limit_matches_request_and_supported_field():
    options = Options(max_tokens=3)
    assert output_limit(options) == 16
    assert (
        output_limit(options, OpenAIResponsesSettings(supports_max_output_tokens=False))
        == 0
    )
    assert output_limit(Options(max_completion_tokens=128)) == 128
    assert output_limit(None) == 0


def test_build_request_body_maps_messages_tools_reasoning_and_cache():
    body = build_request_body(
        [
            Message(role="system", content="Be concise."),
            Message(
                role="user",
                content="Describe this",
                multi_content=[
                    MessageContentPart(type="text", text="Describe this"),
                    MessageContentPart(
                        type="image_url",
                        image_url=ImageURL(
                            url="https://images.example/a.png", detail="high"
                        ),
                    ),
                ],
            ),
        ],
        Options(
            runtime_notice="Use tools when needed.",
            max_tokens=3,
            temperature=0.6,
            tools=[
                Tool(
                    type="function",
                    function=FunctionDef(
                        name="lookup",
                        description="Look up a value",
                        parameters={"type": "object"},
                    ),
                )
            ],
            tool_choice="auto",
            parallel_tool_calls=False,
            reasoning_effort="high",
            prompt_cache_key="cache-key",
            cache_retention="long",
            format={"type": "object"},
        ),
        model="gpt-5.6",
        settings=OpenAIResponsesSettings(),
        thinking_levels=ThinkingLevelMap({"high": "high"}),
        reasoning=True,
        stream=True,
        session_id="session-1",
    )

    assert body["model"] == "gpt-5.6"
    assert body["instructions"] == "Be concise."
    assert body["stream"] is True
    assert body["store"] is False
    assert body["max_output_tokens"] == 16
    assert body["reasoning"] == {"effort": "high", "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"]
    assert body["prompt_cache_key"] == "cache-key"
    assert body["prompt_cache_retention"] == "24h"
    assert "temperature" not in body
    assert body["parallel_tool_calls"] is False
    assert body["tool_choice"] == "auto"
    assert body["tools"][0]["name"] == "lookup"
    assert body["input"][0]["content"][1] == {
        "type": "input_image",
        "image_url": "https://images.example/a.png",
        "detail": "high",
    }
    assert body["input"][-1] == {
        "type": "message",
        "role": "developer",
        "content": "Use tools when needed.",
    }


def test_parse_response_preserves_refusal_tool_metadata_reasoning_and_cache_usage():
    response = parse_response(
        json.dumps(
            {
                "status": "completed",
                "output": [
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [
                            {"type": "summary_text", "text": "Check the facts."}
                        ],
                        "encrypted_content": "opaque",
                    },
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "The result is "},
                            {"type": "refusal", "refusal": "not available"},
                            {"type": "output_text", "text": " today."},
                        ],
                    },
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "lookup",
                        "arguments": '{"key":"value"}',
                    },
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120,
                    "input_tokens_details": {"cached_tokens": 60},
                },
            }
        ).encode()
    )

    assert response.content == "The result is not available today."
    assert response.reasoning_content == "Check the facts."
    assert (
        response.reasoning_metadata["openai_responses_reasoning"][0][
            "encrypted_content"
        ]
        == "opaque"
    )
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls[0].id == "call_1"
    assert response.tool_calls[0].function.name == "lookup"
    assert response.tool_calls[0].function.arguments == '{"key":"value"}'
    assert (
        response.tool_calls[0].provider_metadata["openai_responses_item_id"] == "fc_1"
    )
    assert response.usage.total_tokens == 120
    assert response.usage.cache_read_tokens == 60
    assert response.usage.cache_miss_tokens == 40
    assert response.usage.cache_reported


def test_client_posts_responses_request_with_auth_and_decodes_result():
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["headers"] = {
                key.lower(): value for key, value in self.headers.items()
            }
            captured["body"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"status":"completed","output":[{"type":"message",'
                b'"content":[{"type":"output_text","text":"hello"}]}],'
                b'"usage":{"input_tokens":3,"output_tokens":2}}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAIResponsesClient(
            Endpoint(
                base_url=api.url,
                model="gpt-5.6",
                auth=bearer_auth("sk-test"),
            )
        )
        result = client.chat([Message(role="user", content="hi")])

        assert captured["path"] == "/responses"
        assert captured["headers"]["authorization"] == "Bearer sk-test"
        assert captured["body"]["model"] == "gpt-5.6"
        assert result.content == "hello"
        assert result.usage.total_tokens == 5
    finally:
        api.close()


def test_responses_chat_timeout_is_a_total_deadline():
    response_body = (
        b'{"status":"completed","output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"ok"}]}]}'
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            try:
                for offset in range(0, len(response_body), 8):
                    self.wfile.write(response_body[offset : offset + 8])
                    self.wfile.flush()
                    sleep(0.12)
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAIResponsesClient(
            Endpoint(base_url=api.url, model="m"), chat_timeout=0.3
        )
        with pytest.raises(RuntimeError):
            client.chat([Message(role="user", content="hi")])
    finally:
        api.close()


def test_client_streams_response_deltas_and_terminal_usage():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            assert self.headers["Accept"] == "text/event-stream"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"response.output_text.delta","delta":"answer"}\n\n'
                b'data: {"type":"response.completed","response":{"status":"completed",'
                b'"usage":{"input_tokens":3,"output_tokens":2,"total_tokens":5}}}\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAIResponsesClient(Endpoint(base_url=api.url, model="m"))
        events = list(client.chat_stream([Message(role="user", content="hi")]))
        assert any(
            event.response_type == ResponseType.ANSWER and event.content == "answer"
            for event in events
        )
        assert events[-1].done
        assert events[-1].finish_reason == "stop"
        assert events[-1].usage.total_tokens == 5
    finally:
        api.close()


def test_stream_recovers_terminal_function_call_and_replaces_partial_arguments():
    terminal_call = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "lookup",
        "arguments": '{"city":"Paris"}',
    }
    event_data = [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**terminal_call, "arguments": ""},
        },
        {
            "type": "response.function_call_arguments.delta",
            "output_index": 0,
            "item_id": "fc_1",
            "delta": '{"city":"Par',
        },
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [terminal_call],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        },
    ]
    body = b"".join(
        b"data: " + json.dumps(event).encode() + b"\n\n" for event in event_data
    )

    class Reader:
        def __init__(self, payload):
            from io import BytesIO

            self.stream = BytesIO(payload)

        def read(self, size=-1):
            return self.stream.read(size)

    events = list(process_stream(Reader(body), model="m"))
    final = events[-1]
    assert final.finish_reason == "tool_calls"
    assert final.tool_calls[0].function.name == "lookup"
    assert final.tool_calls[0].function.arguments == '{"city":"Paris"}'
    assert final.tool_calls[0].provider_metadata["openai_responses_item_id"] == "fc_1"
    assert final.usage.total_tokens == 5


def _stream_function_call(
    city: str = "Paris",
    *,
    call_id: str = "call_1",
    item_id: str | None = "fc_1",
    arguments: str | None = None,
):
    call = {
        "type": "function_call",
        "call_id": call_id,
        "name": "lookup",
        "arguments": arguments
        if arguments is not None
        else json.dumps({"city": city}, separators=(",", ":")),
    }
    if item_id is not None:
        call["id"] = item_id
    return call


def _stream_tool_item(event_type: str, item: dict, output_index: int = 0):
    return {"type": event_type, "output_index": output_index, "item": item}


def _stream_tool_delta(
    arguments: str, *, output_index: int = 0, item_id: str | None = "fc_1"
):
    event = {
        "type": "response.function_call_arguments.delta",
        "output_index": output_index,
        "delta": arguments,
    }
    if item_id is not None:
        event["item_id"] = item_id
    return event


_PARIS_CALL = _stream_function_call()
_ANNOUNCED_CALL = _stream_function_call(arguments="")
_PARTIAL_DELTA = _stream_tool_delta('{"city":"Par')
_PARIS_DELTA = _stream_tool_delta('{"city":"Paris"}')
_TERMINAL_TOOL_CALL_CASES = [
    ("terminal only", [], [_PARIS_CALL], False, ['{"city":"Paris"}']),
    (
        "terminal completes partial arguments",
        [
            _stream_tool_item("response.output_item.added", _ANNOUNCED_CALL),
            _PARTIAL_DELTA,
        ],
        [_PARIS_CALL],
        False,
        ['{"city":"Paris"}'],
    ),
    (
        "terminal corrects stale arguments",
        [
            _stream_tool_item("response.output_item.added", _ANNOUNCED_CALL),
            _stream_tool_delta('{"city":"Lyon"}'),
        ],
        [_PARIS_CALL],
        False,
        ['{"city":"Paris"}'],
    ),
    (
        "terminal recovers a missing parallel call",
        [
            _stream_tool_item("response.output_item.added", _ANNOUNCED_CALL),
            _PARIS_DELTA,
            _stream_tool_item("response.output_item.done", _PARIS_CALL),
        ],
        [_PARIS_CALL, _stream_function_call("Tokyo", call_id="call_2", item_id="fc_2")],
        False,
        ['{"city":"Paris"}', '{"city":"Tokyo"}'],
    ),
    (
        "terminal item id completes index-only announcement",
        [
            _stream_tool_item(
                "response.output_item.added",
                _stream_function_call(item_id=None, arguments=""),
            ),
            _stream_tool_delta('{"city":"Paris"}', item_id=None),
        ],
        [_PARIS_CALL],
        False,
        ['{"city":"Paris"}'],
    ),
    (
        "incomplete response keeps a tool call unexecutable",
        [],
        [_PARIS_CALL],
        True,
        ['{"city":"Paris"}'],
    ),
]


@pytest.mark.parametrize(
    ("name", "intermediate", "output", "incomplete", "expected_arguments"),
    _TERMINAL_TOOL_CALL_CASES,
)
def test_stream_terminal_tool_call_recovery_matrix(
    name, intermediate, output, incomplete, expected_arguments
):
    terminal_type = "response.incomplete" if incomplete else "response.completed"
    status = "incomplete" if incomplete else "completed"
    terminal = {
        "type": terminal_type,
        "response": {
            "status": status,
            "output": output,
            "usage": {"input_tokens": 3, "output_tokens": 7, "total_tokens": 10},
        },
    }
    body = b"".join(
        b"data: " + json.dumps(event).encode() + b"\n\n"
        for event in [*intermediate, terminal]
    )

    events = list(process_stream(BytesIO(body), model="m"))

    final = events[-1]
    assert final.response_type == ResponseType.ANSWER, name
    assert final.finish_reason == ("length" if incomplete else "tool_calls"), name
    assert [
        call.function.arguments for call in final.tool_calls
    ] == expected_arguments, name
    assert final.usage.total_tokens == 10


def test_stream_rejects_malformed_terminal_tool_call():
    body = (
        b'data: {"type":"response.completed","response":{"status":"completed",'
        b'"output":[{"type":"function_call","call_id":"call_1",'
        b'"name":"lookup","arguments":42}]}}\n\n'
    )

    events = list(process_stream(BytesIO(body), model="m"))

    assert events[-1].response_type == ResponseType.ERROR
    assert events[-1].finish_reason == "incomplete"
    assert "output.arguments must be a string" in events[-1].content


def test_stream_usage_callback_runs_only_after_terminal_output_is_validated():
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    malformed = {
        "type": "response.completed",
        "response": {
            "status": "completed",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": 42,
                }
            ],
            "usage": usage,
        },
    }
    logged = []
    failed = list(
        process_stream(
            BytesIO(b"data: " + json.dumps(malformed).encode() + b"\n\n"),
            model="m",
            on_usage=logged.append,
        )
    )

    assert failed[-1].response_type == ResponseType.ERROR
    assert logged == []

    completed = {
        "type": "response.completed",
        "response": {"status": "completed", "output": [], "usage": usage},
    }
    events = list(
        process_stream(
            BytesIO(b"data: " + json.dumps(completed).encode() + b"\n\n"),
            model="m",
            on_usage=logged.append,
        )
    )

    assert len(logged) == 1
    assert logged[0].total_tokens == 5
    assert events[-1].usage.total_tokens == 5


def test_stream_refusal_done_item_does_not_duplicate_refusal_deltas():
    refusal = "I cannot help with that request."

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"response.refusal.delta","delta":"I cannot help "}\n\n'
                b'data: {"type":"response.refusal.delta","delta":"with that request."}\n\n'
                b'data: {"type":"response.output_item.done","output_index":0,"item":'
                b'{"type":"message","content":[{"type":"refusal","refusal":"I cannot help with that request."}]}}\n\n'
                b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        events = list(
            OpenAIResponsesClient(Endpoint(base_url=api.url, model="m")).chat_stream(
                [Message(role="user", content="hi")]
            )
        )
        answer = "".join(
            event.content
            for event in events
            if event.response_type == ResponseType.ANSWER
        )
        assert answer == refusal
        assert events[-1].finish_reason == "stop"
    finally:
        api.close()


def test_stream_without_terminal_event_ends_in_incomplete_state():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        events = list(
            OpenAIResponsesClient(Endpoint(base_url=api.url, model="m")).chat_stream(
                [Message(role="user", content="hi")]
            )
        )
        assert events[-1].done
        assert events[-1].finish_reason == "incomplete"
    finally:
        api.close()


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.output_text.delta", "output_index": 1 << 63},
        {
            "type": "response.reasoning_summary_part.added",
            "summary_index": -(1 << 63) - 1,
        },
        {
            "type": "response.completed",
            "response": {
                "status": "completed",
                "usage": {"input_tokens": 1 << 63},
            },
        },
    ],
)
def test_stream_rejects_integer_fields_outside_go_range(event):
    body = b"data: " + json.dumps(event).encode() + b"\n\n"

    events = list(process_stream(BytesIO(body), model="m"))

    assert events[-1].response_type == ResponseType.ERROR
    assert "64-bit range" in events[-1].content


def test_stream_cancellation_does_not_emit_a_spurious_error_chunk():
    started = Event()
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
            )
            self.wfile.flush()
            started.set()
            release.wait(timeout=2)
            try:
                self.wfile.write(
                    b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'
                )
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    cancellation = Event()
    stream = OpenAIResponsesClient(Endpoint(base_url=api.url, model="m")).chat_stream(
        [Message(role="user", content="hi")],
        cancellation_event=cancellation,
    )
    try:
        first = next(stream)
        assert first.response_type == ResponseType.ANSWER
        assert first.content == "partial"
        assert started.wait(timeout=2)

        cancellation.set()
        remaining = list(stream)

        assert not any(event.response_type == ResponseType.ERROR for event in remaining)
        assert not any(event.done for event in remaining)
    finally:
        release.set()
        stream.close()
        api.close()


def test_stream_timeout_is_a_total_deadline_not_an_idle_timeout():
    expected = "abcdefghijklmnopqrst"
    body = (
        b"".join(
            b"data: "
            + json.dumps({"type": "response.output_text.delta", "delta": char}).encode()
            + b"\n\n"
            for char in expected
        )
        + b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    stream = OpenAIResponsesClient(
        Endpoint(base_url=api.url, model="m"), stream_timeout=0.5
    ).chat_stream([Message(role="user", content="hi")])
    try:
        first = next(stream)
        assert first.response_type == ResponseType.ANSWER
        sleep(0.55)
        events = [first, *stream]
        answer = "".join(
            event.content
            for event in events
            if event.response_type == ResponseType.ANSWER
        )

        assert answer
        assert len(answer) < len(expected)
        errors = [
            event.content
            for event in events
            if event.response_type == ResponseType.ERROR
        ]
        assert not errors, errors
        assert not events[-1].done
    finally:
        stream.close()
        api.close()


def test_response_decode_rejects_bad_wire_types_even_on_ignored_content_parts():
    try:
        parse_response(
            b'{"output":[{"type":"message","content":[{"type":"unknown","text":42}]}]}'
        )
    except ValueError as exc:
        assert "content.text must be a string" in str(exc)
    else:
        raise AssertionError("malformed response field must not be silently ignored")


def test_stream_rejects_malformed_fields_on_ignored_output_item_types():
    payload = (
        b'data: {"type":"response.output_item.added","output_index":0,"item":'
        b'{"type":"message","name":42}}\n\n'
        b'data: {"type":"response.completed","response":{"status":"completed"}}\n\n'
    )

    class Reader:
        def __init__(self, data):
            from io import BytesIO

            self.stream = BytesIO(data)

        def read(self, size=-1):
            return self.stream.read(size)

    events = list(process_stream(Reader(payload), model="m"))
    assert events[-1].response_type == ResponseType.ERROR
