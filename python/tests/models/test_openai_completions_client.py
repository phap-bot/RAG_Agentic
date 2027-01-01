import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Event, Thread
from time import sleep

import pytest

from rag_agentic.models.api import ImageURL, Message, MessageContentPart, Options
from rag_agentic.models.endpoint import Endpoint, HTTPError, bearer_auth
from rag_agentic.models.protocols.openai_completions import RequestSettings
from rag_agentic.models.protocols.openai_completions_client import (
    OpenAICompletionsClient,
    _multimodal_not_supported,
)
from rag_agentic.models.stream import ResponseType
from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.runtime import ModelRef, ModelRuntime
from rag_agentic.models.usage_observer import observe_model_usage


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


def test_multimodal_fallback_recognizes_wrapped_http_status_without_retrying_server_errors():
    wrapped_bad_request = RuntimeError("create chat completion")
    wrapped_bad_request.__cause__ = HTTPError(
        400, "image input rejected", {}
    )
    wrapped_server_error = RuntimeError("create chat completion")
    wrapped_server_error.__cause__ = HTTPError(
        500, "image upload backend unavailable", {}
    )

    assert _multimodal_not_supported(wrapped_bad_request)
    assert not _multimodal_not_supported(wrapped_server_error)


def test_chat_sends_body_auth_and_session_cache_affinity(caplog):
    captured = {}
    caplog.set_level(logging.INFO)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured["path"] = self.path
            captured["headers"] = {key.lower(): value for key, value in self.headers.items()}
            captured["body"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAICompletionsClient(
            Endpoint(base_url=api.url + "/v1", model="wire-model", auth=bearer_auth("sk-test")),
            request_settings=RequestSettings(prompt_cache_key=True),
            session_id="business-session",
        )
        result = client.chat([Message(role="user", content="hi")])

        assert result.content == "hello"
        assert result.usage.prompt_tokens == 3
        assert captured["path"] == "/v1/chat/completions"
        assert captured["headers"]["authorization"] == "Bearer sk-test"
        assert captured["headers"]["x-conversation-id"] == "business-session"
        assert captured["headers"]["session_id"] == "business-session"
        assert captured["headers"]["x-client-request-id"] == "business-session"
        assert captured["body"]["prompt_cache_key"] == "business-session"
        assert captured["body"]["model"] == "wire-model"
        assert "[LLM Usage] model=wire-model" in caplog.text
    finally:
        api.close()


def test_weknora_cloud_chat_uses_signed_custom_path_and_fresh_request_ids():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append(
                {
                    "path": self.path,
                    "headers": {key.lower(): value for key, value in self.headers.items()},
                    "body": json.loads(body),
                }
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        resolved = ModelRuntime().resolve(
            ModelRef(
                provider="weknoracloud",
                model="chat",
                base_url=api.url,
                app_id="tenant-app",
                app_secret="tenant-secret",
            )
        )
        client = resolved.create_protocol_client()
        assert client.chat([Message(role="user", content="hello")]).content == "ok"
        assert client.chat([Message(role="user", content="again")]).content == "ok"

        assert [request["path"] for request in requests] == [
            "/api/v1/chat/completions",
            "/api/v1/chat/completions",
        ]
        headers = [request["headers"] for request in requests]
        assert all(item["x-appid"] == "tenant-app" for item in headers)
        assert all(item["x-api-key"] == "tenant-secret" for item in headers)
        assert len({item["x-request-id"] for item in headers}) == 2
        assert all(len(item["x-signature"]) == 32 for item in headers)
        assert [request["body"]["messages"][0]["content"] for request in requests] == [
            "hello",
            "again",
        ]
    finally:
        api.close()


def test_chat_passes_cancellation_event_to_http_transport():
    client = OpenAICompletionsClient(Endpoint(base_url="http://localhost/v1", model="m"))
    cancellation = Event()
    seen = {}
    client.endpoint.new_request = lambda *_args, **_kwargs: object()

    def do(_request, *, timeout=None, cancellation_event=None):
        seen["timeout"] = timeout
        seen["cancellation_event"] = cancellation_event
        return BytesIO(
            b'{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}'
        )

    client.endpoint.do = do
    assert client.chat([], cancellation_event=cancellation).content == "ok"
    assert seen["cancellation_event"] is not None
    assert seen["cancellation_event"].is_set() is False
    cancellation.set()
    assert seen["cancellation_event"].is_set() is True


def test_chat_timeout_is_a_total_deadline():
    response_body = (
        b'{"choices":[{"message":{"role":"assistant","content":"ok"},'
        b'"finish_reason":"stop"}]}'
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
        client = OpenAICompletionsClient(
            Endpoint(base_url=api.url, model="m"), chat_timeout=0.3
        )
        with pytest.raises(RuntimeError):
            client.chat([Message(role="user", content="hi")])
    finally:
        api.close()


def test_chat_retries_once_without_images_when_provider_rejects_multimodal():
    class Observer:
        def __init__(self):
            self.retries = []

        def observe(self, _usage):
            pass

        def retry(self, error):
            self.retries.append(error)

    bodies = []
    observer = Observer()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            if len(bodies) == 1:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"image input not supported")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"fallback ok"},"finish_reason":"stop"}]}')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAICompletionsClient(Endpoint(base_url=api.url, model="m"))
        with observe_model_usage(observer):
            result = client.chat(
                [
                    Message(
                        role="user",
                        multi_content=[
                            MessageContentPart(
                                type="image_url",
                                image_url=ImageURL(url="data:image/png;base64,aGVsbG8=")),
                        ],
                    )
                ]
            )

        assert result.content == "fallback ok"
        assert len(bodies) == 2
        assert bodies[0]["messages"][0]["content"][0]["type"] == "image_url"
        assert bodies[1]["messages"][0]["content"] == ""
        assert len(observer.retries) == 1
    finally:
        api.close()


def test_image_required_chat_does_not_retry_as_text():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"image input not supported")

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAICompletionsClient(Endpoint(base_url=api.url, model="m"))
        message = Message(
            role="user",
            multi_content=[
                MessageContentPart(
                    type="image_url",
                    image_url=ImageURL(url="data:image/png;base64,aGVsbG8="),
                )
            ],
        )

        with pytest.raises(RuntimeError, match="image input not supported"):
            client.chat([message], Options(require_image_input=True))

        assert len(bodies) == 1
        assert bodies[0]["messages"][0]["content"][0]["type"] == "image_url"
    finally:
        api.close()


def test_chat_stream_yields_assembled_response_and_closes_http_response():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n\n'
                b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n\n'
                b'data: [DONE]\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = OpenAICompletionsClient(Endpoint(base_url=api.url, model="m"))
        events = list(client.chat_stream([Message(role="user", content="hi")]))
        assert [event.response_type for event in events] == [
            ResponseType.THINKING,
            ResponseType.THINKING,
            ResponseType.ANSWER,
            ResponseType.ANSWER,
        ]
        assert events[0].content == "think"
        assert events[2].content == "answer"
        assert events[-1].done
    finally:
        api.close()


def test_chat_stream_stops_without_error_after_cancellation():
    started = Event()
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            self.wfile.flush()
            started.set()
            release.wait(timeout=2)
            try:
                self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    cancellation = Event()
    stream = OpenAICompletionsClient(
        Endpoint(base_url=api.url, model="m")
    ).chat_stream([Message(role="user", content="hi")], cancellation_event=cancellation)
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


def test_chat_stream_timeout_is_a_total_deadline():
    expected = "abcdefghijklmnopqrst"
    body = b"".join(
        b"data: "
        + json.dumps({"choices": [{"delta": {"content": char}}]}).encode()
        + b"\n\n"
        for char in expected
    ) + b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'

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
    stream = OpenAICompletionsClient(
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
        assert not any(event.response_type == ResponseType.ERROR for event in events)
        assert not events[-1].done
    finally:
        stream.close()
        api.close()


def test_chat_stream_raw_dump_records_request_and_provider_packets(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("WEKNORA_LLM_STREAM_RAW_DUMP_DIR", str(tmp_path))
    monkeypatch.delenv("WEKNORA_LLM_STREAM_RAW_DUMP", raising=False)

    class Response(BytesIO):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    response = Response(
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":2,"total_tokens":7}}\n\n'
        b'data: [DONE]\n\n'
    )
    set_ssrf_whitelist_from_raw("127.0.0.1")
    client = OpenAICompletionsClient(Endpoint(base_url="http://127.0.0.1", model="wire/model"))
    client.endpoint.do = lambda _request, timeout=None, cancellation_event=None: response

    events = list(client.chat_stream([Message(role="user", content="hi")]))

    assert events[-1].usage.total_tokens == 7
    assert "[LLM Usage] model=wire/model" in caplog.text
    assert response.closed
    dumps = list(Path(tmp_path).glob("llm_stream_wire_model_*.jsonl"))
    assert len(dumps) == 1
    lines = [json.loads(line) for line in dumps[0].read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "request"
    assert lines[0]["model"] == "wire/model"
    assert lines[0]["data"]["messages"][0]["content"] == "hi"
    assert lines[1] == {"choices": [{"delta": {"content": "answer"}}]}
    assert lines[2]["usage"]["total_tokens"] == 7


def test_chat_stream_close_after_first_event_closes_response(monkeypatch):
    monkeypatch.delenv("WEKNORA_LLM_STREAM_RAW_DUMP_DIR", raising=False)
    monkeypatch.delenv("WEKNORA_LLM_STREAM_RAW_DUMP", raising=False)

    class Response(BytesIO):
        was_closed = False

        def close(self):
            self.was_closed = True
            super().close()

    response = Response(
        b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    )
    set_ssrf_whitelist_from_raw("127.0.0.1")
    client = OpenAICompletionsClient(Endpoint(base_url="http://127.0.0.1", model="m"))
    client.endpoint.do = lambda _request, timeout=None, cancellation_event=None: response

    stream = client.chat_stream([Message(role="user", content="hi")])
    assert next(stream).content == "partial"
    stream.close()
    assert response.was_closed
