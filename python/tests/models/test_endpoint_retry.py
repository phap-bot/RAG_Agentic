import pytest
from threading import Event

from rag_agentic.models.endpoint import Endpoint, HTTPError, RetryPolicy, TransportError


class _Response:
    def __init__(self, body):
        self.body = body
        self.closed = False

    def read(self):
        return self.body

    def close(self):
        self.closed = True


def test_post_json_with_retry_retries_only_transport_failures(monkeypatch):
    endpoint = Endpoint(base_url="https://api.example/v1")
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

    decoded = endpoint.post_json_with_retry(
        "/embeddings",
        {"model": "m"},
        retry=RetryPolicy(max_retries=1, base_delay_seconds=0, max_delay_seconds=0),
        label="embedding",
    )

    assert decoded == {"data": []}
    assert attempts == 2
    assert responses[0].closed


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
