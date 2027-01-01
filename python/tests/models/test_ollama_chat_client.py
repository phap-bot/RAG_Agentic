import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.api import (
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    Tool,
    ToolCall,
)
from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.protocols.ollama import build_chat_request
from rag_agentic.models.protocols.ollama import validate_chat_chunk
from rag_agentic.models.protocols.ollama_client import OllamaChatClient
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.protocols.ollama import resolve_image_for_ollama
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.stream import ResponseType


class LocalAPI:
    def __init__(self, handler):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def test_build_chat_request_maps_multicontent_tools_and_runtime_options():
    request = build_chat_request(
        [
            Message(role="system", content="system"),
            Message(
                role="user",
                content="",
                multi_content=[
                    MessageContentPart(type="text", text="identify"),
                    MessageContentPart(
                        type="image_url",
                        image_url=ImageURL(url="data:image/png;base64,aGVsbG8="),
                    ),
                ],
            ),
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="call_native",
                        function=FunctionCall(name="lookup", arguments='{"q":"x"}'),
                    ),
                    ToolCall(
                        id="7", function=FunctionCall(name="legacy", arguments="{}")
                    ),
                ],
            ),
            Message(
                role="tool", name="lookup", tool_call_id="call_native", content="ok"
            ),
        ],
        Options(
            runtime_notice="fresh instruction",
            temperature=0.0,
            top_p=0.8,
            max_completion_tokens=50,
            thinking=True,
            format={"type": "object"},
            tools=[
                Tool(
                    type="function",
                    function=FunctionDef(
                        name="lookup",
                        description="Find data",
                        parameters={"type": "object"},
                    ),
                ),
                Tool(type="function", function=FunctionDef(name="no-schema")),
            ],
        ),
        model="qwen3",
        stream=True,
    )

    assert request["model"] == "qwen3"
    assert request["stream"] is True
    assert request["messages"][0] == {"role": "system", "content": "system"}
    assert request["messages"][1]["content"] == "identify"
    assert request["messages"][1]["images"] == ["aGVsbG8="]
    assert request["messages"][2]["tool_calls"][0] == {
        "id": "call_native",
        "function": {"index": 0, "name": "lookup", "arguments": {"q": "x"}},
    }
    assert request["messages"][2]["content"] == ""
    assert request["messages"][2]["tool_calls"][1]["function"]["index"] == 7
    assert request["messages"][3]["tool_call_id"] == "call_native"
    assert request["messages"][3]["tool_name"] == "lookup"
    assert request["messages"][-1] == {"role": "user", "content": "fresh instruction"}
    assert request["options"] == {"temperature": 0.0, "top_p": 0.8, "num_predict": 50}
    assert request["think"] is True
    assert request["format"] == {"type": "object"}
    assert request["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Find data",
                "parameters": {"type": "object", "properties": None},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "no-schema",
                "parameters": {"type": "", "properties": None},
            },
        },
    ]


@pytest.mark.parametrize(
    "tool_id",
    ["٧", " 7", "7 ", "9223372036854775808", "-9223372036854775809"],
)
def test_ollama_tool_ids_follow_go_atoi_rules(tool_id):
    request = build_chat_request(
        [
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id=tool_id,
                        function=FunctionCall(name="lookup", arguments="{}"),
                    )
                ],
            ),
            Message(role="tool", name="lookup", tool_call_id=tool_id),
        ],
        Options(),
        model="qwen3",
        stream=False,
    )

    call = request["messages"][0]["tool_calls"][0]
    assert call["id"] == tool_id
    assert call["function"]["index"] == 0
    assert request["messages"][1]["tool_call_id"] == tool_id


def test_ollama_tool_ids_accept_signed_ascii_ints_in_go_range():
    request = build_chat_request(
        [
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="+7",
                        function=FunctionCall(name="lookup", arguments="{}"),
                    )
                ],
            ),
            Message(role="tool", name="lookup", tool_call_id="-7"),
        ],
        Options(),
        model="qwen3",
        stream=False,
    )

    assert request["messages"][0]["tool_calls"][0]["function"]["index"] == 7
    assert "id" not in request["messages"][0]["tool_calls"][0]
    assert "tool_call_id" not in request["messages"][1]


def test_tool_schema_matches_ollama_typed_schema_fields():
    request = build_chat_request(
        [],
        Options(
            tools=[
                Tool(
                    type="function",
                    function=FunctionDef(
                        name="search",
                        parameters={
                            "type": "object",
                            "$defs": {"entry": {"type": "string"}},
                            "required": ["query"],
                            "additionalProperties": False,
                            "properties": {
                                "query": {
                                    "type": ["string"],
                                    "description": "text to search",
                                    "minLength": 2,
                                },
                                "limit": {
                                    "type": ["integer", "null"],
                                    "items": {"type": "string", "ignored": True},
                                    "enum": [1, 2],
                                    "required": ["nested"],
                                    "properties": {
                                        "nested": {"type": "boolean", "ignored": True}
                                    },
                                },
                            },
                        },
                    ),
                )
            ]
        ),
        model="m",
    )

    assert request["tools"][0]["function"]["parameters"] == {
        "type": "object",
        "$defs": {"entry": {"type": "string"}},
        "properties": {
            "query": {"type": "string", "description": "text to search"},
            "limit": {
                "type": ["integer", "null"],
                "items": {"type": "string", "ignored": True},
                "enum": [1, 2],
                "required": ["nested"],
                "properties": {"nested": {"type": "boolean"}},
            },
        },
        "required": ["query"],
    }


def test_chat_checks_service_and_parses_response_and_usage():
    captured = {}

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/api/tags":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models":[{"name":"qwen3:latest"}]}')
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != "/api/chat":
                self.send_error(404)
                return
            captured["body"] = json.loads(
                self.rfile.read(int(self.headers["Content-Length"]))
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'{"message":{"role":"assistant","content":"answer"},'
                b'"done":true,"done_reason":"stop","prompt_eval_count":9,"eval_count":4}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OllamaChatClient(Endpoint(base_url=api.url, model="qwen3"))
        result = client.chat([Message(role="user", content="question")], Options())
        assert captured["body"]["messages"] == [{"role": "user", "content": "question"}]
        assert result.content == "answer"
        assert result.finish_reason == "stop"
        assert result.usage.prompt_tokens == 9
        assert result.usage.completion_tokens == 4
        assert result.usage.total_tokens == 13
        assert result.usage.cache_status == "unsupported"
    finally:
        api.close()


def test_chat_pulls_a_missing_model_before_requesting_chat():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            calls.append(("HEAD", self.path))
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            calls.append((self.path, None))
            if self.path == "/":
                self.send_response(200)
                self.end_headers()
            elif self.path == "/api/tags":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models":[]}')
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/pull":
                self.wfile.write(b'{"status":"success"}\n')
            elif self.path == "/api/chat":
                self.wfile.write(b'{"message":{"content":"ready"},"done":true}')
            else:
                self.send_error(404)

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OllamaChatClient(Endpoint(base_url=api.url, model="qwen3"))
        result = client.chat([Message(role="user", content="hi")])
        assert result.content == "ready"
        pull = next(body for path, body in calls if path == "/api/pull")
        assert pull == {"name": "qwen3", "stream": True}
        assert calls[-1][0] == "/api/chat"
    finally:
        api.close()


def test_stream_accumulates_complete_tool_frames_and_propagates_finish_reason():
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.end_headers()
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"models":[{"name":"m:latest"}]}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'{"message":{"thinking":"thinking"},"done":false}\n'
                b'{"message":{"content":"answer","tool_calls":[{"id":"call_a",'
                b'"function":{"index":0,"name":"lookup","arguments":{"x":1}}}]},"done":false}\n'
                b'{"message":{"tool_calls":[{"id":"call_b",'
                b'"function":{"index":1,"name":"second","arguments":{"y":2}}}]},"done":false}\n'
                b'{"message":{},"done":true,"done_reason":"length",'
                b'"prompt_eval_count":5,"eval_count":6}\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OllamaChatClient(Endpoint(base_url=api.url, model="m"))
        events = list(client.chat_stream([Message(role="user", content="hi")]))
        assert any(
            event.response_type == ResponseType.THINKING and event.content == "thinking"
            for event in events
        )
        assert any(
            event.response_type == ResponseType.ANSWER and event.content == "answer"
            for event in events
        )
        tool_events = [
            event for event in events if event.response_type == ResponseType.TOOL_CALL
        ]
        assert [event.tool_calls[0].function.name for event in tool_events] == [
            "lookup",
            "second",
        ]
        final = events[-1]
        assert final.done and final.finish_reason == "length"
        assert [call.id for call in final.tool_calls] == ["call_a", "call_b"]
        assert [call.function.arguments for call in final.tool_calls] == [
            '{"x":1}',
            '{"y":2}',
        ]
        assert final.usage.total_tokens == 11
    finally:
        api.close()


def test_service_chat_rejects_end_of_stream_before_done():
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/tags":
                self.wfile.write(b'{"models":[{"name":"m:latest"}]}')

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"message":{"content":"partial"},"done":false}\n')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        service = OllamaService(base_url=api.url)
        with pytest.raises(EOFError, match="before done"):
            list(service.chat({"model": "m", "stream": True}, stream=True))
    finally:
        api.close()


def test_ollama_generate_streams_chunks_and_preserves_incomplete_eof_behavior():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            requests.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'{"response":"first","done":false}\n'
                b'{"response":"last","done":false}\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        service = OllamaService(base_url=api.url)
        result = list(service.generate({"model": "m", "prompt": "hello"}))
        assert [item["response"] for item in result] == ["first", "last"]
        assert requests == [("/api/generate", {"model": "m", "prompt": "hello"})]
    finally:
        api.close()


def test_ollama_generate_supports_non_streaming_and_provider_errors():
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()
            if request.get("prompt") == "fail":
                self.wfile.write(b'{"error":"model unavailable"}')
            else:
                self.wfile.write(b'{"response":"answer","done":true}')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        service = OllamaService(base_url=api.url)
        assert list(
            service.generate(
                {"model": "m", "prompt": "hello", "stream": False}
            )
        ) == [{"response": "answer", "done": True}]
        with pytest.raises(RuntimeError, match="model unavailable"):
            list(service.generate({"model": "m", "prompt": "fail"}))
    finally:
        api.close()


def test_stream_decoder_rejects_invalid_ollama_created_at_timestamp():
    with pytest.raises(ValueError, match="created_at must be an RFC3339 timestamp"):
        validate_chat_chunk({"created_at": "not-a-timestamp", "done": True})


@pytest.mark.parametrize(
    "created_at",
    [
        "2026-12-08T01:02:03Z",
        "2026-12-08T01:02:03.123456789Z",
        "2026-12-08T01:02:03.123456789+07:00",
    ],
)
def test_stream_decoder_accepts_go_rfc3339_fractional_precision(created_at):
    assert validate_chat_chunk({"created_at": created_at, "done": True})["done"]


@pytest.mark.parametrize(
    "chunk",
    [
        {"eval_count": 1 << 63},
        {"total_duration": -(1 << 63) - 1},
        {
            "message": {
                "tool_calls": [
                    {"function": {"index": 1 << 63, "arguments": {}}}
                ]
            }
        },
    ],
)
def test_stream_decoder_rejects_integer_values_outside_go_range(chunk):
    with pytest.raises(ValueError, match="64-bit integer"):
        validate_chat_chunk(chunk)


def test_ollama_image_resolution_reads_application_storage_bytes():
    image = b"stored-image"
    resolved = resolve_image_for_ollama(
        "minio://bucket/key.png",
        lambda storage_url: image if storage_url == "minio://bucket/key.png" else None,
    )
    assert resolved == image


def test_ollama_image_resolution_rejects_internal_and_redirected_urls():
    class RedirectHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = LocalAPI(RedirectHandler)
    try:
        set_ssrf_whitelist_from_raw("127.0.0.1")
        assert (
            resolve_image_for_ollama("http://169.254.169.254/latest/meta-data/") is None
        )
        assert resolve_image_for_ollama(server.url + "/image.png") is None
    finally:
        server.close()
        set_ssrf_whitelist_from_raw("")
