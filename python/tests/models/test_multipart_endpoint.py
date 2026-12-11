from email import policy
from email.parser import BytesParser
from io import BytesIO

import pytest

import rag_agentic.models.endpoint as endpoint_module
from rag_agentic.models.endpoint import (
    Endpoint,
    HTTPError,
    MAX_RESPONSE_BYTES,
    ResponseTooLargeError,
    RetryPolicy,
    TransportError,
    encode_multipart,
    read_response_capped,
)
from rag_agentic.models.protocols.openai_transcriptions_client import (
    OpenAITranscriptionsClient,
)
from rag_agentic.models.transcription_contracts import TranscriptionRequest, TranscriptionsSettings


class Response:
    def __init__(self, body):
        self.body = BytesIO(body)
        self.closed = False

    def read(self, size=-1):
        return self.body.read(size)

    def close(self):
        self.closed = True


def test_encode_multipart_writes_extension_bearing_file_before_ordered_fields():
    body, content_type = encode_multipart(
        [("model", "whisper-1"), ("response_format", "verbose_json")],
        file_field="file",
        file_name=r"C:\\private\\meeting.wav",
        file_data=b"audio-bytes",
        boundary="unit-test-boundary",
    )
    message = BytesParser(policy=policy.default).parsebytes(
        b"MIME-Version: 1.0\r\nContent-Type: "
        + content_type.encode("ascii")
        + b"\r\n\r\n"
        + body
    )

    parts = list(message.iter_parts())
    assert [part.get_param("name", header="content-disposition") for part in parts] == [
        "file", "model", "response_format"
    ]
    assert parts[0].get_filename() == "meeting.wav"
    assert parts[0].get_content_type() == "text/plain"
    assert parts[0].get_payload(decode=True) == b"audio-bytes"
    assert parts[1].get_payload(decode=True) == b"whisper-1"


def test_post_multipart_with_retry_reuses_identical_signed_body(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    auth_payloads = []
    endpoint = Endpoint(
        auth=lambda _headers, body: auth_payloads.append(body),
    )
    body, content_type = encode_multipart(
        [("model", "whisper-1")],
        file_field="file",
        file_name="meeting.wav",
        file_data=b"audio-bytes",
        boundary="stable-boundary",
    )
    requests = []
    responses = []

    def do(request, *, timeout=None, cancellation_event=None):
        requests.append(request)
        if len(requests) == 1:
            raise TransportError("send request", OSError("connection reset"))
        response = Response(b'{"text":"done"}')
        responses.append(response)
        return response

    monkeypatch.setattr(endpoint, "do", do)
    result = endpoint.post_multipart_with_retry(
        "https://api.example/audio/transcriptions",
        body,
        content_type,
        retry=RetryPolicy(max_retries=1, base_delay_seconds=0, max_delay_seconds=0),
        label="transcription",
    )

    assert result == {"text": "done"}
    assert len(requests) == 2
    assert [request.body for request in requests] == [body, body]
    assert auth_payloads == [body, body]
    assert all(request.headers["Content-Type"] == content_type for request in requests)
    assert responses[0].closed


def test_post_multipart_with_retry_does_not_retry_vendor_errors(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    endpoint = Endpoint()
    attempts = 0

    def do(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise HTTPError(400, "unsupported audio", {})

    monkeypatch.setattr(endpoint, "do", do)
    with pytest.raises(HTTPError, match="unsupported audio"):
        endpoint.post_multipart_with_retry(
            "https://api.example/audio/transcriptions",
            b"body",
            "multipart/form-data; boundary=x",
            retry=RetryPolicy(max_retries=3, base_delay_seconds=0, max_delay_seconds=0),
        )

    assert attempts == 1


def test_post_multipart_with_retry_rejects_non_multipart_content_type():
    with pytest.raises(ValueError, match="not a multipart content type"):
        Endpoint().post_multipart_with_retry("https://api.example", b"body", "application/json")


def test_openai_transcription_uses_go_default_zero_retry_budget(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    endpoint = Endpoint(base_url="https://api.example/v1", model="whisper-1")
    attempts = 0

    def do(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        raise TransportError("send request", OSError("connection reset"))

    monkeypatch.setattr(endpoint, "do", do)
    client = OpenAITranscriptionsClient(endpoint, TranscriptionsSettings())

    with pytest.raises(TransportError):
        client.transcribe(TranscriptionRequest(b"audio", "meeting.wav"))

    assert attempts == 1


def test_read_response_capped_accepts_exact_limit_and_rejects_without_truncation():
    assert MAX_RESPONSE_BYTES == 64 << 20
    assert read_response_capped(BytesIO(b"abcd"), 4) == b"abcd"
    with pytest.raises(ResponseTooLargeError, match="response exceeds maximum size"):
        read_response_capped(BytesIO(b"abcdef"), 4)


def test_read_response_capped_uses_production_limit_when_limit_is_non_positive(monkeypatch):
    monkeypatch.setattr(endpoint_module, "MAX_RESPONSE_BYTES", 4)
    assert read_response_capped(BytesIO(b"abcd"), 0) == b"abcd"
    with pytest.raises(ResponseTooLargeError):
        read_response_capped(BytesIO(b"abcde"), -1)


def test_oversized_multipart_reply_is_not_retried(monkeypatch):
    monkeypatch.setattr(endpoint_module, "validate_url_for_ssrf", lambda _url: None)
    monkeypatch.setattr(endpoint_module, "MAX_RESPONSE_BYTES", 4)
    endpoint = Endpoint()
    attempts = 0
    responses = []

    def do(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        response = Response(b"12345")
        responses.append(response)
        return response

    monkeypatch.setattr(endpoint, "do", do)
    with pytest.raises(ResponseTooLargeError):
        endpoint.post_multipart_with_retry(
            "https://api.example/audio/transcriptions",
            b"request",
            "multipart/form-data; boundary=x",
            retry=RetryPolicy(max_retries=3, base_delay_seconds=0, max_delay_seconds=0),
        )

    assert attempts == 1
    assert responses[0].closed
