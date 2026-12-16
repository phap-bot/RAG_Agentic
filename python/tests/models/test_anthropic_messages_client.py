import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread
from time import sleep

import pytest

from rag_agentic.models.api import (
    ImageURL,
    Message,
    MessageContentPart,
)
from rag_agentic.models.endpoint import Endpoint, header_auth
from rag_agentic.models.protocols.anthropic_messages import AnthropicMessagesSettings
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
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


def test_chat_posts_messages_with_auth_version_and_composed_beta_header(caplog):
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
                b'{"content":[{"type":"thinking","thinking":"hmm","signature":"sig"},'
                b'{"type":"text","text":"hello"}],"stop_reason":"end_turn",'
                b'"usage":{"input_tokens":4,"output_tokens":2}}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    caplog.set_level(logging.INFO)
    try:
        client = AnthropicMessagesClient(
            Endpoint(
                base_url=api.url,
                model="claude-test",
                auth=header_auth("x-api-key", "secret"),
                headers={"anthropic-beta": "customer-beta"},
            ),
            settings=AnthropicMessagesSettings(
                beta_headers=("catalog-beta",), version=""
            ),
        )
        response = client.chat([Message(role="user", content="hi")])

        assert captured["path"] == "/v1/messages"
        assert captured["headers"]["x-api-key"] == "secret"
        assert captured["headers"]["anthropic-version"] == "2023-06-01"
        assert captured["headers"]["anthropic-beta"] == "catalog-beta,customer-beta"
        assert captured["body"]["model"] == "claude-test"
        assert captured["body"]["max_tokens"] == 4096
        assert response.content == "hello"
        assert response.reasoning_signature == "anthropic-messages:sig"
        assert response.usage.total_tokens == 6
        assert "[LLM Usage] model=claude-test" in caplog.text
    finally:
        api.close()


def test_chat_timeout_is_a_total_deadline():
    response_body = (
        b'{"content":[{"type":"text","text":"ok"}],'
        b'"stop_reason":"end_turn"}'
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
        client = AnthropicMessagesClient(
            Endpoint(base_url=api.url, model="m"), chat_timeout=0.3
        )
        with pytest.raises(RuntimeError):
            client.chat([Message(role="user", content="hi")])
    finally:
        api.close()


def test_chat_collects_sse_when_proxy_ignores_non_stream_request():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"proxy"}}\n\n'
                b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}\n\n'
                b'data: {"type":"message_stop"}\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = AnthropicMessagesClient(Endpoint(base_url=api.url, model="m"))
        response = client.chat([Message(role="user", content="hi")])
        assert response.content == "proxy"
        assert response.finish_reason == "end_turn"
        assert response.usage.completion_tokens == 1
    finally:
        api.close()


def test_chat_stream_writes_opt_in_packet_dump_and_usage(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("WEKNORA_LLM_STREAM_RAW_DUMP_DIR", str(tmp_path))
    caplog.set_level(logging.INFO)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            assert self.headers["Accept"] == "text/event-stream"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(
                b'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"streamed"}}\n\n'
                b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"input_tokens":3,"output_tokens":2}}\n\n'
                b'data: {"type":"message_stop"}\n\n'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = AnthropicMessagesClient(Endpoint(base_url=api.url, model="m"))
        events = list(client.chat_stream([Message(role="user", content="hi")]))
        assert any(
            event.response_type == ResponseType.ANSWER and event.content == "streamed"
            for event in events
        )
        assert events[-1].usage.total_tokens == 5
        assert "[LLM Usage] model=m" in caplog.text
        dump = next(Path(tmp_path).glob("llm_stream_m_*.jsonl"))
        records = [
            json.loads(line) for line in dump.read_text(encoding="utf-8").splitlines()
        ]
        assert records[0]["type"] == "request"
        assert records[0]["data"]["model"] == "m"
        assert records[1]["type"] == "content_block_delta"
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
            self.wfile.write(
                b'data: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"text_delta","text":"partial"}}\n\n'
            )
            self.wfile.flush()
            started.set()
            release.wait(timeout=2)
            try:
                self.wfile.write(b'data: {"type":"message_stop"}\n\n')
                self.wfile.flush()
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    cancellation = Event()
    stream = AnthropicMessagesClient(Endpoint(base_url=api.url, model="m")).chat_stream(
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


def test_chat_stream_timeout_is_a_total_deadline():
    text = "abcdefghijklmnopqrst"
    body = b"".join(
        b"data: "
        + json.dumps(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": char},
            }
        ).encode()
        + b"\n\n"
        for char in text
    ) + b'data: {"type":"message_stop"}\n\n'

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
    stream = AnthropicMessagesClient(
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


def test_chat_retries_without_images_for_multimodal_rejection():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(
                json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            )
            if len(bodies) == 1:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"image input not supported")
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                b'{"content":[{"type":"text","text":"fallback"}],"stop_reason":"end_turn"}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        client = AnthropicMessagesClient(Endpoint(base_url=api.url, model="m"))
        response = client.chat(
            [
                Message(
                    role="user",
                    content="question",
                    multi_content=[
                        MessageContentPart(
                            type="image_url",
                            image_url=ImageURL(url="https://img.example/a.png"),
                        )
                    ],
                )
            ]
        )
        assert response.content == "fallback"
        assert len(bodies) == 2
        assert bodies[0]["messages"][0]["content"][0]["type"] == "image"
        assert bodies[1]["messages"][0]["content"][0]["text"] == "question"
    finally:
        api.close()


def test_resolve_url_supports_common_messages_base_url_shapes():
    cases = {
        "https://api.anthropic.com": "https://api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1": "https://api.anthropic.com/v1/messages",
        "https://api.anthropic.com/v1beta": "https://api.anthropic.com/v1beta/messages",
        "https://proxy.example/anthropic/v1": "https://proxy.example/anthropic/v1/messages",
        "https://proxy.example/v1/messages": "https://proxy.example/v1/messages",
    }
    for base, expected in cases.items():
        assert (
            AnthropicMessagesClient(Endpoint(base_url=base)).resolve_url() == expected
        )
