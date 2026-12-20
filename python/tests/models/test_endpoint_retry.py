import pytest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from threading import Event, Thread

from rag_agentic.models.endpoint import Endpoint, HTTPError, RetryPolicy, TransportError
from rag_agentic.models.usage_observer import observe_model_usage


class _Response:
    def __init__(self, body):
        self.body = BytesIO(body)
        self.closed = False

    def read(self, size=-1):
        return self.body.read(size)

    def close(self):
        self.closed = True


def test_post_json_with_retry_retries_only_transport_failures(monkeypatch):
    class Observer:
        def __init__(self):
            self.retries = []

        def observe(self, _usage):
            pass

        def retry(self, error):
            self.retries.append(error)

    endpoint = Endpoint(base_url="https://api.example/v1")
    observer = Observer()
    responses = []
    attempts = 0

    def post_json(url, body, *, timeout=None):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TransportError("send request", OSError("connection reset"))
        response = _Response(b'{"data": []}')
        responses.append(response)
        return response

    monkeypatch.setattr(endpoint, "post_json", post_json)

    with observe_model_usage(observer):
        decoded = endpoint.post_json_with_retry(
            "/embeddings",
            {"model": "m"},
            retry=RetryPolicy(max_retries=1, base_delay_seconds=0, max_delay_seconds=0),
            label="embedding",
        )

    assert decoded == {"data": []}
    assert attempts == 2
    assert responses[0].closed
    assert len(observer.retries) == 1
    assert isinstance(observer.retries[0], TransportError)


def test_post_json_with_retry_retries_reply_cut_off_while_reading(monkeypatch):
    import rag_agentic.models.endpoint as endpoint_module
    import rag_agentic.models.http_transport as transport_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "is_whitelisted", lambda _host: True)
    attempts = 0

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal attempts
            self.rfile.read(int(self.headers["Content-Length"]))
            attempts += 1
            if attempts == 1:
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b'{"data":')
                self.wfile.flush()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    endpoint = Endpoint(base_url=f"http://127.0.0.1:{server.server_port}")
    try:
        decoded = endpoint.post_json_with_retry(
            "/embeddings",
            {"model": "m"},
            retry=RetryPolicy(
                max_retries=1, base_delay_seconds=0, max_delay_seconds=0
            ),
            label="embedding",
        )
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    assert decoded == {"data": []}
    assert attempts == 2


def test_post_json_with_retry_can_retry_selected_vendor_statuses(monkeypatch):
    endpoint = Endpoint(base_url="https://api.example/v1")
    attempts = 0

    def post_json(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise HTTPError(503, "temporarily unavailable", {})
        return _Response(b'{"ok": true}')

    monkeypatch.setattr(endpoint, "post_json", post_json)

    result = endpoint.post_json_with_retry(
        "/rerank",
        {},
        retry=RetryPolicy(max_retries=1, base_delay_seconds=0, max_delay_seconds=0),
        retryable_statuses={503},
    )

    assert result == {"ok": True}
    assert attempts == 2


@pytest.mark.parametrize(
    ("failure", "retry"),
    [
        (HTTPError(400, "bad input", {}), False),
        (ValueError("decode response: invalid JSON"), False),
        (TransportError("send request", OSError("refused")), True),
    ],
)
def test_post_json_with_retry_respects_retry_error_class(monkeypatch, failure, retry):
    endpoint = Endpoint(base_url="https://api.example/v1")
    attempts = 0

    def post_json(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise failure

    monkeypatch.setattr(endpoint, "post_json", post_json)

    with pytest.raises(type(failure)):
        endpoint.post_json_with_retry(
            "/embeddings",
            {},
            retry=RetryPolicy(max_retries=1, base_delay_seconds=0, max_delay_seconds=0),
            label="embedding",
        )

    assert attempts == (2 if retry else 1)


def test_post_json_with_retry_does_not_retry_malformed_json(monkeypatch):
    endpoint = Endpoint(base_url="https://api.example/v1")
    response = _Response(b"not-json")
    attempts = 0

    def post_json(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        return response

    monkeypatch.setattr(endpoint, "post_json", post_json)

    with pytest.raises(ValueError, match="decode response"):
        endpoint.post_json_with_retry(
            "/embeddings",
            {},
            retry=RetryPolicy(max_retries=3, base_delay_seconds=0, max_delay_seconds=0),
        )

    assert attempts == 1
    assert response.closed


def test_post_json_with_retry_cancellation_interrupts_backoff(monkeypatch):
    endpoint = Endpoint(base_url="https://api.example/v1")
    cancellation = Event()
    attempts = 0

    def post_json(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        cancellation.set()
        raise TransportError("send request", OSError("connection reset"))

    monkeypatch.setattr(endpoint, "post_json", post_json)

    with pytest.raises(RuntimeError, match="request canceled"):
        endpoint.post_json_with_retry(
            "/embeddings",
            {},
            retry=RetryPolicy(max_retries=2, base_delay_seconds=10),
            cancellation_event=cancellation,
        )

    assert attempts == 1


def test_post_json_with_retry_cancels_an_inflight_transport(monkeypatch):
    import rag_agentic.models.endpoint as endpoint_module
    import rag_agentic.models.http_transport as transport_module

    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(transport_module.security, "is_whitelisted", lambda _host: True)
    started = Event()
    release = Event()
    cancellation = Event()
    outcome = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            started.set()
            release.wait(timeout=5)
            try:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server_thread = Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    endpoint = Endpoint(base_url=f"http://127.0.0.1:{server.server_port}")

    def call():
        try:
            endpoint.post_json_with_retry(
                "/rank",
                {"query": "q"},
                retry=RetryPolicy(max_retries=3, base_delay_seconds=0),
                cancellation_event=cancellation,
            )
            outcome.append(None)
        except BaseException as exc:
            outcome.append(exc)

    worker = Thread(target=call, daemon=True)
    worker.start()
    try:
        assert started.wait(timeout=2)
        cancellation.set()
        worker.join(timeout=1)

        assert not worker.is_alive()
        assert len(outcome) == 1
        assert isinstance(outcome[0], RuntimeError)
        assert "request canceled" in str(outcome[0])
    finally:
        release.set()
        worker.join(timeout=2)
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)
