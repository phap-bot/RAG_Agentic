import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
from time import sleep

import pytest

from rag_agentic.models.api import (
    API,
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    REASONING_HIGH,
    REASONING_LOW,
    ThinkingLevelMap,
    Tool,
    ToolCall,
)
from rag_agentic.models.endpoint import Endpoint, header_auth
from rag_agentic.models.protocols.google_generative_ai import (
    GoogleGenerativeAISettings,
    build_request_body,
    map_finish_reason,
    parse_response,
    process_stream,
    sanitize_parameters,
)
from rag_agentic.models.protocols.google_generative_ai_client import GoogleGenerativeAIClient
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.stream import ResponseType


def _json(value):
    return json.loads(json.dumps(value))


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


def test_build_request_body_preserves_gemini_messages_tools_and_signatures():
    messages = [
        Message(role="system", content="Be helpful."),
        Message(
            role="user",
            multi_content=[
                MessageContentPart(type="image_url", image_url=ImageURL(url="data:image/png;base64,AAAA")),
                MessageContentPart(type="text", text="Describe this."),
            ],
        ),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    type="function",
                    function=FunctionCall("weather", '{"city":"Paris"}'),
                    provider_metadata={"thought_signature": b'"sig-1"'},
                )
            ],
        ),
        Message(role="tool", tool_call_id="call-1", content='{"temp":20}'),
        Message(role="tool", tool_call_id="call-2", name="clock", content="noon"),
    ]
    options = Options(
        temperature=0.7,
        max_tokens=1024,
        reasoning_effort=REASONING_HIGH,
        tool_choice="auto",
        tools=[
            Tool(
                type="function",
                function=FunctionDef(
                    name="weather",
                    description="Weather lookup",
                    parameters={
                        "$schema": "ignored",
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "city": {"type": "string", "default": "Paris"},
                            "label": {"type": ["null", "string"]},
                        },
                    },
                ),
            )
        ],
    )

    body = build_request_body(
        messages,
        options,
        model="gemini-2.5-pro",
        settings=GoogleGenerativeAISettings(),
        thinking_levels=ThinkingLevelMap({"high": "high"}),
        reasoning=True,
    )

    assert body["systemInstruction"] == {"parts": [{"text": "Be helpful."}]}
    assert body["contents"] == [
        {
            "role": "user",
            "parts": [
                {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
                {"text": "Describe this."},
            ],
        },
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {"id": "call-1", "name": "weather", "args": {"city": "Paris"}},
                    "thoughtSignature": "sig-1",
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call-1",
                        "name": "weather",
                        "response": {"result": {"temp": 20}},
                    }
                },
                {
                    "functionResponse": {
                        "id": "call-2",
                        "name": "clock",
                        "response": {"result": "noon"},
                    }
                },
            ],
        },
    ]
    schema = body["tools"][0]["functionDeclarations"][0]["parameters"]
    assert schema == {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "label": {"type": "string", "nullable": True},
        },
    }
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "AUTO"}}
    assert body["generationConfig"]["thinkingConfig"] == {
        "thinkingBudget": 24576,
        "includeThoughts": True,
    }


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        (
            {"type": "object", "properties": {"q": {"type": ["string", "null"]}}},
            {"type": "object", "properties": {"q": {"type": "string", "nullable": True}}},
        ),
        (
            {"properties": {"filters": {"type": ["object", "null"], "properties": {"tags": {"type": "array", "items": {"type": ["string", "null"]}}}}}},
            {"properties": {"filters": {"type": "object", "nullable": True, "properties": {"tags": {"type": "array", "items": {"type": "string", "nullable": True}}}}}},
        ),
        (
            {"properties": {"title": {"type": ["string", "null"]}, "types": {"type": ["string", "integer", "null"]}}},
            {"properties": {"title": {"type": "string", "nullable": True}, "types": {"type": ["string", "integer", "null"]}}},
        ),
        (
            {"properties": {"additionalProperties": {"type": "string"}, "title": {"type": "string"}}, "default": "x", "additionalProperties": False},
            {"properties": {"additionalProperties": {"type": "string"}, "title": {"type": "string"}}},
        ),
    ],
)
def test_tool_schema_sanitization_matches_google_schema_shape(schema, expected):
    assert sanitize_parameters(schema) == expected


@pytest.mark.parametrize(
    ("mode", "level", "mapped", "expected"),
    [
        ("budget", "auto", {}, {"thinkingBudget": -1, "includeThoughts": True}),
        ("budget", "off", {"off": None}, None),
        ("level", "off", {"off": None}, None),
        ("level", "auto", {}, {"includeThoughts": True}),
        ("level", REASONING_LOW, {"low": None, "high": "HIGH"}, {"thinkingLevel": "medium", "includeThoughts": True}),
        ("none", REASONING_HIGH, {}, None),
    ],
)
def test_thinking_config_obeys_gemini_mode_and_catalog_levels(mode, level, mapped, expected):
    options = Options(reasoning_effort=level)
    body = build_request_body(
        [Message(role="user", content="hello")],
        options,
        settings=GoogleGenerativeAISettings(thinking_mode=mode),
        thinking_levels=ThinkingLevelMap(mapped),
        reasoning=True,
    )
    assert body.get("generationConfig", {}).get("thinkingConfig") == expected


def test_runtime_notice_and_json_format_are_sent_as_user_context():
    body = build_request_body(
        [Message(role="system", content="rules"), Message(role="user", content="answer")],
        Options(runtime_notice="runtime constraint", format={"type": "object"}),
    )

    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "answer"}]},
        {"role": "user", "parts": [{"text": 'runtime constraint\nUse this JSON schema: {"type":"object"}'}]},
    ]
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_bytes_json_format_is_inserted_without_string_escaping():
    body = build_request_body(
        [Message(role="user", content="answer")],
        Options(format=b'{"type":"object"}'),
    )

    assert body["contents"][0]["parts"][0]["text"] == 'answer\nUse this JSON schema: {"type":"object"}'


def test_google_client_builds_native_and_streaming_urls_with_encoded_query():
    endpoint = Endpoint(
        base_url="https://generativelanguage.googleapis.com",
        model="gemini-2.5-pro",
        query={"key": "a b"},
    )
    client = GoogleGenerativeAIClient(endpoint)

    assert client.request_url() == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent?key=a+b"
    assert client.request_url(stream=True) == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?key=a+b&alt=sse"

    endpoint.url = "https://relay.example/custom:generateContent?route=1"
    assert client.request_url(stream=True) == "https://relay.example/custom:streamGenerateContent?route=1&key=a+b&alt=sse"


def test_runtime_resolved_google_chat_factory_creates_google_client():
    from rag_agentic.models.runtime import ModelRef, ModelRuntime

    resolved = ModelRuntime().resolve(
        ModelRef(provider="gemini", model="gemini-2.5-flash", api_key="key")
    )

    client = resolved.create_client()

    assert isinstance(client.inner, GoogleGenerativeAIClient)
    assert client.endpoint is resolved.endpoint
    assert client.reasoning


def test_parse_response_maps_thoughts_tools_usage_and_finish_reason():
    result = parse_response(
        b'''{"candidates":[{"content":{"parts":[
          {"text":"think","thought":true,"thoughtSignature":"sig-thought"},
          {"text":"answer"},
          {"functionCall":{"id":"fc-1","name":"lookup","args":{"q":"x"}},"thoughtSignature":"sig-call"}
        ]},"finishReason":"STOP"}],"usageMetadata":{
          "promptTokenCount":10,"toolUsePromptTokenCount":2,"candidatesTokenCount":5,
          "thoughtsTokenCount":3,"totalTokenCount":20,"cachedContentTokenCount":4}}'''
    )

    assert result.content == "answer"
    assert result.reasoning_content == "think"
    assert result.reasoning_signature == f"{API.GOOGLE_GENERATIVE_AI}:sig-call"
    assert result.finish_reason == "tool_calls"
    assert result.tool_calls[0].function == FunctionCall("lookup", '{"q":"x"}')
    assert result.tool_calls[0].provider_metadata["thought_signature"] == b'"sig-call"'
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (12, 8, 20)
    assert (result.usage.cache_read_tokens, result.usage.cache_miss_tokens, result.usage.cache_status) == (4, 8, "hit")


def test_parse_response_preserves_original_function_argument_json():
    result = parse_response(
        b'{"candidates":[{"content":{"parts":[{"functionCall":{"name":"f","args":{"a":1,"b":2}}}]}}]}'
    )

    assert result.tool_calls[0].function.arguments == '{"a":1,"b":2}'


def test_parse_response_treats_null_strings_as_go_zero_values():
    result = parse_response(
        b'{"candidates":[{"content":{"parts":[{"text":null},'
        b'{"text":null,"thought":true},{"functionCall":{"id":null,'
        b'"name":null,"args":null}}]},"finishReason":null}]}'
    )

    assert result.content == ""
    assert result.reasoning_content == ""
    assert result.finish_reason == ""
    assert result.tool_calls[0].id.startswith("call_")
    assert result.tool_calls[0].function == FunctionCall("", "{}")


def test_parse_response_rejects_non_integer_usage_counts():
    with pytest.raises(ValueError, match="promptTokenCount must be an integer"):
        parse_response(
            b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],'
            b'"usageMetadata":{"promptTokenCount":1.5}}'
        )


@pytest.mark.parametrize(
    "payload",
    [
        b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"promptFeedback":{"blockReason":1}}',
        b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}},{"finishReason":1}]}',
        b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"error":{"code":9223372036854775808}}',
        b'{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"totalTokenCount":9223372036854775808}}',
    ],
)
def test_parse_response_rejects_malformed_known_fields_even_when_unused(payload):
    with pytest.raises(ValueError, match="decode response"):
        parse_response(payload)


@pytest.mark.parametrize(
    ("reason", "has_tools", "expected"),
    [
        ("STOP", False, "stop"),
        ("STOP", True, "tool_calls"),
        ("MAX_TOKENS", False, "length"),
        ("SAFETY", False, "content_filter"),
        ("IMAGE_RECITATION", False, "content_filter"),
        ("MALFORMED_FUNCTION_CALL", False, "malformed_function_call"),
    ],
)
def test_finish_reason_maps_gemini_vocabulary(reason, has_tools, expected):
    assert map_finish_reason(reason, has_tools) == expected


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b'{"error":{"message":"bad request"}}', "API error: bad request"),
        (b'{"promptFeedback":{"blockReason":"SAFETY"}}', "blocked: SAFETY"),
        (b'{"candidates":[]}', "no response from API"),
    ],
)
def test_parse_response_surfaces_api_and_block_errors(payload, message):
    with pytest.raises(RuntimeError, match=message):
        parse_response(payload)


def test_process_stream_surfaces_prompt_feedback_block():
    stream = b'data: {"promptFeedback":{"blockReason":"SAFETY"}}\n\n'
    events = list(process_stream(__import__("io").BytesIO(stream)))

    assert events[-1].response_type == ResponseType.ERROR
    assert "blocked: SAFETY" in events[-1].content


def test_process_stream_rejects_malformed_unused_candidate_fields():
    stream = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]}},'
        b'{"finishReason":1}]}'
        b"\n\n"
    )
    events = list(process_stream(__import__("io").BytesIO(stream)))

    assert events[-1].response_type == ResponseType.ERROR
    assert "candidates[1].finishReason" in events[-1].content


def test_process_stream_emits_thinking_answer_tool_and_terminal_usage():
    stream = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"think","thought":true}]}}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"hello"}]}}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc","name":"lookup","args":{"q":"x"}},"thoughtSignature":"sig"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":3}}\n\n'
    )
    events = list(process_stream(__import__("io").BytesIO(stream), model="gemini"))

    assert any(event.response_type == ResponseType.THINKING and event.content == "think" for event in events)
    assert any(event.response_type == ResponseType.ANSWER and event.content == "hello" for event in events)
    assert any(event.response_type == ResponseType.TOOL_CALL and event.data["tool_name"] == "lookup" for event in events)
    final = events[-1]
    assert final.done and final.finish_reason == "tool_calls"
    assert final.usage.total_tokens == 3
    assert final.tool_calls[0].function.arguments == '{"q":"x"}'
    assert final.data["reasoning_signature"] == f"{API.GOOGLE_GENERATIVE_AI}:sig"


def test_process_stream_treats_null_text_and_finish_reason_as_zero_values():
    stream = (
        b'data: {"candidates":[{"content":{"parts":[{"text":null},'
        b'{"functionCall":{"id":null,"name":null,"args":null}}]},'
        b'"finishReason":null}]}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"answer"}]},'
        b'"finishReason":"STOP"}]}\n\n'
    )
    events = list(process_stream(__import__("io").BytesIO(stream), model="gemini"))

    answers = [
        event.content
        for event in events
        if event.response_type == ResponseType.ANSWER and event.content
    ]
    assert answers == ["answer"]
    assert events[-1].finish_reason == "tool_calls"
    assert events[-1].tool_calls[0].function.name == ""
    assert events[-1].tool_calls[0].function.arguments == "{}"


def test_google_client_chat_posts_native_url_and_key_header():
    observed = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            observed["path"] = self.path
            observed["key"] = self.headers.get("x-goog-api-key")
            observed["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload = b'{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    set_ssrf_whitelist_from_raw("127.0.0.1")
    try:
        endpoint = Endpoint(
            base_url=f"http://127.0.0.1:{server.server_port}/v1beta",
            model="gemini-test",
            auth=header_auth("x-goog-api-key", "secret"),
        )
        client = GoogleGenerativeAIClient(endpoint)

        response = client.chat([Message(role="user", content="hello")])

        assert response.content == "ok"
        assert observed["path"] == "/v1beta/models/gemini-test:generateContent"
        assert observed["key"] == "secret"
        assert observed["body"]["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_google_chat_timeout_is_a_total_deadline():
    response_body = (
        b'{"candidates":[{"content":{"parts":[{"text":"ok"}]},'
        b'"finishReason":"STOP"}]}'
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
        client = GoogleGenerativeAIClient(
            Endpoint(base_url=api.url, model="m"), chat_timeout=0.3
        )
        with pytest.raises(RuntimeError):
            client.chat([Message(role="user", content="hi")])
    finally:
        api.close()


def test_google_client_chat_stream_uses_stream_method_and_emits_terminal_answer():
    observed = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            observed["path"] = self.path
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = b'data: {"candidates":[{"content":{"parts":[{"text":"streamed"}]},"finishReason":"STOP"}]}\n\n'
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    set_ssrf_whitelist_from_raw("127.0.0.1")
    try:
        endpoint = Endpoint(
            base_url=f"http://127.0.0.1:{server.server_port}/v1beta",
            model="gemini-test",
        )
        events = list(
            GoogleGenerativeAIClient(endpoint).chat_stream(
                [Message(role="user", content="hello")]
            )
        )

        assert observed["path"] == "/v1beta/models/gemini-test:streamGenerateContent?alt=sse"
        assert any(event.content == "streamed" for event in events)
        assert events[-1].done and events[-1].finish_reason == "stop"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_google_stream_stops_without_error_after_cancellation():
    started = Event()
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}\n\n'
            )
            self.wfile.flush()
            started.set()
            release.wait(timeout=2)
            try:
                self.wfile.write(
                    b'data: {"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}\n\n'
                )
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    cancellation = Event()
    stream = GoogleGenerativeAIClient(Endpoint(base_url=api.url, model="m")).chat_stream(
        [Message(role="user", content="hi")], cancellation_event=cancellation
    )
    try:
        first = next(stream)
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


def test_google_stream_timeout_is_a_total_deadline():
    text = "abcdefghijklmnopqrst"
    body = b"".join(
        b"data: "
        + json.dumps(
            {"candidates": [{"content": {"parts": [{"text": char}]}}]}
        ).encode()
        + b"\n\n"
        for char in text
    ) + b'data: {"candidates":[{"content":{"parts":[]},"finishReason":"STOP"}]}\n\n'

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
    stream = GoogleGenerativeAIClient(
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
        assert len(answer) < len(text)
        assert not any(event.response_type == ResponseType.ERROR for event in events)
        assert not events[-1].done
    finally:
        stream.close()
        api.close()
