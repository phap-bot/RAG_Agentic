import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from rag_agentic.models.api import ImageURL, Message, MessageContentPart, Options
from rag_agentic.models.endpoint import Endpoint, bearer_auth
from rag_agentic.models.protocols.openai_completions import RequestSettings
from rag_agentic.models.protocols.openai_completions_client import OpenAICompletionsClient
from rag_agentic.models.stream import ResponseType
from rag_agentic.models.security import set_ssrf_whitelist_from_raw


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


def test_chat_sends_body_auth_and_session_cache_affinity():
    captured = {}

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
    finally:
        api.close()


def test_chat_retries_once_without_images_when_provider_rejects_multimodal():
    bodies = []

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
