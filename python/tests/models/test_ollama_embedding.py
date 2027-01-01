import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
import time

import pytest

from rag_agentic.models.protocols.ollama_embedding import OllamaEmbedder
from rag_agentic.models.protocols.ollama_service import (
    OllamaRequestCancelled,
    OllamaService,
)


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


def test_ollama_model_management_operations_match_service_contract():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.end_headers()
            elif self.path == "/api/version":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"version":"0.6.2"}')
            elif self.path == "/api/tags":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    b'{"models":[{"name":"llama3:latest","size":42,'
                    b'"digest":"abc","modified_at":"2025-01-02T03:04:05Z"},'
                    b'{},{"name":null,"size":null,"digest":null,'
                    b'"modified_at":null}]}'
                )
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/show":
                self.wfile.write(b'{"modelfile":"FROM llama3"}')
            elif self.path == "/api/create":
                self.wfile.write(b'{"status":"creating"}\n{"status":"success"}\n')
            else:
                self.send_error(404)

        def do_DELETE(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        service = OllamaService(base_url=api.url)
        assert service.get_version() == "0.6.2"
        assert service.list_models() == ["llama3:latest", "", ""]
        detailed = service.list_models_detailed()
        assert detailed[0].name == "llama3:latest"
        assert detailed[0].size == 42
        assert detailed[0].digest == "abc"
        assert detailed[0].modified_at.isoformat() == "2025-01-02T03:04:05+00:00"
        assert detailed[1].modified_at.year == 1
        assert detailed[2].modified_at.year == 1
        assert service.get_model_info("llama3") == {"modelfile": "FROM llama3"}
        service.create_model("custom", "FROM llama3")
        service.delete_model("custom")
        assert OllamaService.is_valid_model_name("llama3:latest")
        assert not OllamaService.is_valid_model_name("")
        assert not OllamaService.is_valid_model_name("model name")
        assert requests == [
            ("/api/show", {
                "model": "", "system": "", "template": "", "verbose": False,
                "options": None, "name": "llama3",
            }),
            ("/api/create", {"model": "custom", "template": "FROM llama3"}),
            ("/api/delete", {"model": "", "name": "custom"}),
        ]
    finally:
        api.close()


@pytest.mark.parametrize(
    "model",
    [
        {"name": 42},
        {"size": 1 << 63},
        {"modified_at": "2025-01-02T03:04:05"},
        {"details": {"families": ["text", 42]}},
    ],
)
def test_ollama_model_list_rejects_values_go_sdk_cannot_decode(model):
    service = OllamaService(optional=True)
    payload = json.dumps({"models": [model]}).encode()
    service._request_bytes = lambda *_args, **_kwargs: payload  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="model at index 0 is invalid"):
        service.list_models()


def test_optional_ollama_version_reports_unavailable_without_network_call():
    service = OllamaService(base_url="http://127.0.0.1:1", optional=True)
    assert service.get_version() == "unavailable"


def test_batch_embed_sends_ollama_options_and_returns_float32_vectors():
    requests = []
    lifecycle = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            lifecycle.append(self.path)
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            lifecycle.append(self.path)
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/tags":
                self.wfile.write(b'{"models":[{"name":"nomic-embed-text:latest"}]}')

        def do_POST(self):
            requests.append(
                (
                    self.path,
                    json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
                )
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(
                b'{"model":"nomic-embed-text:latest","embeddings":[[0.1,-0.2],[1,2]]}'
            )

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        service = OllamaService(base_url=api.url)
        embedder = OllamaEmbedder(
            service=service,
            model_name="",
            dimensions=3,
            model_id="embedding-model-id",
            supports_dimension_override=True,
            extra_config={"keep_alive": "30m"},
        )

        vectors = embedder.batch_embed(["first", "second"])

        assert embedder.get_model_name() == "nomic-embed-text"
        assert embedder.get_dimensions() == 3
        assert embedder.get_model_id() == "embedding-model-id"
        assert vectors == [[0.10000000149011612, -0.20000000298023224], [1.0, 2.0]]
        assert requests == [
            (
                "/api/embed",
                {
                    "model": "nomic-embed-text",
                    "input": ["first", "second"],
                    "keep_alive": "30m0s",
                    "truncate": True,
                    "dimensions": 3,
                    "options": {},
                },
            )
        ]
        assert lifecycle == ["/", "/api/tags", "/"]
    finally:
        api.close()


def test_batch_embed_pulls_missing_model_before_embedding():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            calls.append(("HEAD", self.path))
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            calls.append(("GET", self.path))
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/tags":
                self.wfile.write(b'{"models":[]}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(("POST", self.path, body))
            self.send_response(200)
            self.end_headers()
            if self.path == "/api/pull":
                self.wfile.write(b'{"status":"success"}\n')
            elif self.path == "/api/embed":
                self.wfile.write(b'{"embeddings":[[0.5]]}')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        embedder = OllamaEmbedder(
            service=OllamaService(base_url=api.url), model_name="missing-model"
        )

        assert embedder.batch_embed(["text"]) == [[0.5]]
        assert [call[:2] for call in calls] == [
            ("HEAD", "/"),
            ("GET", "/api/tags"),
            ("HEAD", "/"),
            ("HEAD", "/"),
            ("GET", "/api/tags"),
            ("POST", "/api/pull"),
            ("HEAD", "/"),
            ("POST", "/api/embed"),
        ]
        assert calls[5][2] == {"name": "missing-model", "stream": True}
    finally:
        api.close()


def test_embedding_request_uses_dial_timeout_without_limiting_model_runtime():
    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

        def do_GET(self):
            self.send_response(200)
            self.end_headers()

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            time.sleep(0.15)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"embeddings":[[1]]}')

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        response = OllamaService(base_url=api.url, connect_timeout=0.05).embeddings(
            {"model": "m", "input": ["text"], "options": {}}
        )
        assert response == {"embeddings": [[1]]}
    finally:
        api.close()


def test_embedder_propagates_caller_timeout_to_ollama_service():
    captured = {}

    class Service:
        def ensure_model_available(self, _model_name, *, timeout=None):
            captured["ensure_timeout"] = timeout

        def embeddings(self, _request, *, timeout=None):
            captured["timeout"] = timeout
            return {"embeddings": [[0.5]]}

    embedder = OllamaEmbedder(service=Service(), model_name="m")
    assert embedder.batch_embed(["text"], timeout=12.5) == [[0.5]]
    assert captured["ensure_timeout"] == 12.5
    assert captured["timeout"] == 12.5


def test_embedder_propagates_batch_cancellation_to_ollama_service():
    captured = {}
    cancellation_event = Event()

    class Service:
        def ensure_model_available(self, _model_name, *, cancellation_event=None):
            captured["ensure_cancellation_event"] = cancellation_event

        def embeddings(self, _request, *, cancellation_event=None):
            captured["cancellation_event"] = cancellation_event
            return {"embeddings": [[0.5]]}

    embedder = OllamaEmbedder(service=Service(), model_name="m")
    assert embedder.batch_embed(["text"], cancellation_event=cancellation_event) == [
        [0.5]
    ]
    assert captured["cancellation_event"] is cancellation_event
    assert captured["ensure_cancellation_event"] is cancellation_event


def test_ollama_embedding_http_request_closes_when_cancelled():
    from concurrent.futures import ThreadPoolExecutor

    class Connection:
        def __init__(self):
            self.closed = Event()

        def close(self):
            self.closed.set()

    class Response:
        def __init__(self, connection, read_started):
            self.connection = connection
            self.read_started = read_started

        def read(self):
            self.read_started.set()
            assert self.connection.closed.wait(timeout=2)
            raise OSError("socket closed")

        def close(self):
            pass

    service = OllamaService(optional=True)
    connection = Connection()
    read_started = Event()
    service._open = lambda *_args, **_kwargs: (  # type: ignore[method-assign]
        connection,
        Response(connection, read_started),
    )
    cancellation_event = Event()

    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(
            service._request_bytes,
            "POST",
            "/api/embed",
            {},
            cancellation_event=cancellation_event,
        )
        assert read_started.wait(timeout=2)
        cancellation_event.set()
        with pytest.raises(OllamaRequestCancelled, match="Ollama request canceled"):
            request.result(timeout=2)


def test_embedding_cancellation_prevents_ollama_health_check(monkeypatch):
    service = OllamaService(optional=True)
    cancellation_event = Event()
    cancellation_event.set()
    attempted_requests = []

    def open_request(method, path, *_args, **_kwargs):
        attempted_requests.append((method, path))
        raise AssertionError("a canceled embedding request must not contact Ollama")

    monkeypatch.setattr(service, "_open", open_request)

    with pytest.raises(OllamaRequestCancelled, match="Ollama request canceled"):
        service.embeddings({}, cancellation_event=cancellation_event)

    assert attempted_requests == []


def test_ensure_model_available_propagates_cancellation_to_check_and_pull(monkeypatch):
    service = OllamaService(optional=False)
    service._available = True
    cancellation_event = Event()
    calls = []

    def model_unavailable(model_name, *, timeout=None, cancellation_event=None):
        calls.append(("check", model_name, timeout, cancellation_event))
        return False

    def pull_model(model_name, *, timeout=None, cancellation_event=None):
        calls.append(("pull", model_name, timeout, cancellation_event))

    monkeypatch.setattr(service, "is_model_available", model_unavailable)
    monkeypatch.setattr(service, "pull_model", pull_model)

    service.ensure_model_available(
        "m", timeout=2.5, cancellation_event=cancellation_event
    )

    assert calls == [
        ("check", "m", 2.5, cancellation_event),
        ("pull", "m", 2.5, cancellation_event),
    ]


def test_batch_embed_omits_unrequested_dimensions_and_nonpositive_truncation():
    service = OllamaService(base_url="http://127.0.0.1:1", optional=True)
    embedder = OllamaEmbedder(
        service=service,
        model_name="custom",
        truncate_prompt_tokens=-5,
        dimensions=768,
        supports_dimension_override=False,
    )

    request = embedder.build_embedding_request(["query"])

    assert request == {
        "model": "custom",
        "input": ["query"],
        "options": {},
        "truncate": True,
    }


@pytest.mark.parametrize(
    ("truncate_prompt_tokens", "expected_options"),
    [(0, {}), (2048, {"num_ctx": 2048})],
)
def test_ollama_embedding_truncates_at_model_context_or_explicit_num_ctx(
    truncate_prompt_tokens, expected_options
):
    embedder = OllamaEmbedder(
        service=OllamaService(base_url="http://127.0.0.1:1", optional=True),
        model_name="bge-m3",
        truncate_prompt_tokens=truncate_prompt_tokens,
    )

    assert embedder.build_embedding_request(["text"]) == {
        "model": "bge-m3",
        "input": ["text"],
        "options": expected_options,
        "truncate": True,
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", None),
        ("30m", "30m0s"),
        ("1.5h", "1h30m0s"),
        ("0", "0s"),
        ("-1", -1),
    ],
)
def test_ollama_embedding_keep_alive_matches_go_duration_wire_value(value, expected):
    embedder = OllamaEmbedder(
        service=OllamaService(base_url="http://127.0.0.1:1", optional=True),
        model_name="m",
        extra_config={"keep_alive": value},
    )

    request = embedder.build_embedding_request(["text"])

    if expected is None:
        assert "keep_alive" not in request
    else:
        assert request["keep_alive"] == expected


@pytest.mark.parametrize("value", ["forever", "30", "-2m", "999999999999999999999h"])
def test_ollama_embedding_rejects_invalid_keep_alive(value):
    with pytest.raises(ValueError, match="invalid Ollama embedding keep_alive"):
        OllamaEmbedder(
            service=OllamaService(base_url="http://127.0.0.1:1", optional=True),
            model_name="m",
            extra_config={"keep_alive": value},
        )


def test_embed_returns_one_vector_and_rejects_empty_response():
    class Service:
        def ensure_model_available(self, _model_name):
            pass

        def embeddings(self, _request):
            return {"embeddings": [[0.25]]}

    embedder = OllamaEmbedder(service=Service(), model_name="m")
    assert embedder.embed("text") == [0.25]

    class EmptyService(Service):
        def embeddings(self, _request):
            return {"embeddings": []}

    empty_embedder = OllamaEmbedder(service=EmptyService(), model_name="m")
    with pytest.raises(RuntimeError, match="failed to embed text"):
        empty_embedder.embed("text")


@pytest.mark.parametrize(
    "response",
    [
        b"[]",
        b'{"embeddings":["not-a-vector"]}',
        b'{"embeddings":[[true]]}',
        b'{"embeddings":[[1e100]]}',
        b'{"embeddings":[[1e400]]}',
        b'{"embeddings":[[NaN]]}',
        b'{"embeddings":[[1]],"total_duration":"fast"}',
        b'{"embeddings":[[1]],"total_duration":9223372036854775808}',
        b'{"embeddings":[[1]],"prompt_eval_count":1.5}',
    ],
)
def test_ollama_embedding_rejects_invalid_response_shapes(response):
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
            self.wfile.write(response)

        def log_message(self, *_args):
            pass

    api = LocalAPI(Handler)
    try:
        embedder = OllamaEmbedder(
            service=OllamaService(base_url=api.url), model_name="m"
        )
        with pytest.raises(RuntimeError, match="failed to get embedding vectors"):
            embedder.batch_embed(["text"])
    finally:
        api.close()
