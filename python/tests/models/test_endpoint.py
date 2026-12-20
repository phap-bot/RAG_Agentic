from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from rag_agentic.models.endpoint import Endpoint, HTTPError, bearer_auth
from rag_agentic.models.chat_langfuse import llm_usage_attribution
from rag_agentic.models.http_transport import parse_retry_after
from rag_agentic.models.security import set_ssrf_whitelist_from_raw


@pytest.fixture(autouse=True)
def whitelist_fixture_hosts():
    set_ssrf_whitelist_from_raw("api.example,other.example,127.0.0.1")


def test_resolve_uses_explicit_url_or_base_path_and_appends_query():
    assert Endpoint(base_url="https://api.example/v1/").resolve("/chat/completions") == "https://api.example/v1/chat/completions"
    assert Endpoint(url="https://api.example/custom?x=1", query={"api-version": "2025-01"}).resolve("/ignored") == (
        "https://api.example/custom?x=1&api-version=2025-01"
    )


def test_new_request_signs_exact_body_and_reserves_protocol_headers():
    signed = []
    endpoint = Endpoint(
        base_url="https://api.example/v1",
        model="m",
        auth=lambda headers, body: (signed.append(body), headers.update({"Authorization": "signed"})),
        headers={
            "X-Custom": "value",
            "authorization": "attacker",
            "Content-Type": "text/plain",
            "Accept": "application/json",
            "X-Conversation-ID": "untrusted",
        },
    )

    request = endpoint.new_request(
        "https://api.example/v1/chat/completions",
        {"prompt": "hi"},
        stream=True,
        session_id="conversation-1",
    )

    assert request.method == "POST"
    assert request.body == b'{"prompt":"hi"}'
    assert signed == [request.body]
    assert request.headers["Authorization"] == "signed"
    assert request.headers["Content-Type"] == "application/json"
    assert request.headers["Accept"] == "text/event-stream"
    assert request.headers["X-Custom"] == "value"
    assert request.headers["User-Agent"] == "WeKnora"
    assert request.headers["X-Conversation-ID"] == "conversation-1"

    request_without_session = endpoint.new_request("https://api.example/v1/chat/completions", {})
    assert "X-Conversation-ID" not in request_without_session.headers


def test_endpoint_inherits_session_attribution_without_leaking_between_calls():
    endpoint = Endpoint(
        headers={"X-Conversation-ID": "static-session", "X-Custom": "kept"}
    )

    with llm_usage_attribution(session_id="session-a"):
        first = endpoint.new_request("https://api.example/model", {})
        explicit = endpoint.new_request(
            "https://api.example/model", {}, session_id="explicit-session"
        )
    with llm_usage_attribution(session_id="session-b"):
        second = endpoint.new_request("https://api.example/model", {})
    without_session = endpoint.new_request("https://api.example/model", {})

    assert first.headers["X-Conversation-ID"] == "session-a"
    assert explicit.headers["X-Conversation-ID"] == "explicit-session"
    assert second.headers["X-Conversation-ID"] == "session-b"
    assert "X-Conversation-ID" not in without_session.headers
    assert endpoint.headers["X-Conversation-ID"] == "static-session"
    assert first.headers["X-Custom"] == "kept"


def test_new_encoded_request_preserves_prepared_multipart_bytes_and_content_type():
    signed = []
    body = b"--boundary\r\nfile-bytes\r\n--boundary--\r\n"
    endpoint = Endpoint(
        auth=lambda headers, payload: (
            signed.append(payload), headers.update({"Authorization": "signed"})
        ),
        headers={"X-Tenant": "tenant", "Content-Type": "text/plain"},
    )

    request = endpoint.new_encoded_request(
        "https://api.example/v1/audio/transcriptions",
        body,
        "multipart/form-data; boundary=boundary",
    )

    assert request.body is body
    assert signed == [body]
    assert request.headers["Authorization"] == "signed"
    assert request.headers["Content-Type"] == "multipart/form-data; boundary=boundary"
    assert request.headers["X-Tenant"] == "tenant"


def test_new_request_uses_configured_user_agent():
    request = Endpoint(user_agent="vikingdb-go-sdk-knowledge/0.0.11").new_request(
        "https://api.example/rerank", {}
    )

    assert request.headers["User-Agent"] == "vikingdb-go-sdk-knowledge/0.0.11"


def test_deployment_auth_and_secret_headers_are_not_sent_off_origin():
    endpoint = Endpoint(
        base_url="https://api.example",
        auth=bearer_auth("secret"),
        headers={"X-Deployment-Token": "secret-header", "X-User-Header": "kept"},
        deployment_secret_origin="https://api.example:443",
        deployment_auth=True,
        deployment_header_keys={"x-deployment-token"},
    )

    request = endpoint.new_request("https://other.example/chat", {}, stream=False)

    assert "Authorization" not in request.headers
    assert "X-Deployment-Token" not in request.headers
    assert request.headers["X-User-Header"] == "kept"


def test_endpoint_rejects_unsafe_url_before_preparing_request():
    with pytest.raises(ValueError, match="endpoint SSRF check failed"):
        Endpoint(base_url="https://api.example").new_request("http://169.254.169.254/latest", {})


def test_do_posts_and_surfaces_http_errors():
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received["path"] = self.path
            received["body"] = self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(429)
            self.send_header("Retry-After", "12")
            self.end_headers()
            self.wfile.write(b"rate limited")

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    set_ssrf_whitelist_from_raw("127.0.0.1")
    try:
        endpoint = Endpoint(base_url=f"http://127.0.0.1:{httpd.server_port}")
        with pytest.raises(HTTPError, match="status 429") as caught:
            endpoint.post_json("/chat", {"model": "m"})
        assert caught.value.body == "rate limited"
        assert caught.value.retry_after() == timedelta(seconds=12)
        assert received == {"path": "/chat", "body": b'{"model":"m"}'}
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_parse_retry_after_matches_seconds_and_http_date_forms():
    now = datetime(2026, 9, 26, 12, 0, 0, tzinfo=timezone.utc)
    future_at = now + timedelta(seconds=90)
    future = format_datetime(future_at, usegmt=True)
    future_rfc850 = future_at.strftime("%A, %d-%b-%y %H:%M:%S GMT")
    future_ansi = (
        f"{future_at.strftime('%a %b')} {future_at.day:2d} "
        f"{future_at.strftime('%H:%M:%S %Y')}"
    )
    past = format_datetime(now - timedelta(minutes=1), usegmt=True)

    cases = [
        ("", timedelta(0)),
        ("30", timedelta(seconds=30)),
        (" 5 ", timedelta(seconds=5)),
        ("0", timedelta(0)),
        ("-3", timedelta(0)),
        (future, timedelta(seconds=90)),
        (future_rfc850, timedelta(seconds=90)),
        (future_ansi, timedelta(seconds=90)),
        (past, timedelta(0)),
        ("Sun, 26 Sep 2026 12:01:30 GMT", timedelta(0)),
        ("Sat, 26 Sep 2026 12:01:30", timedelta(0)),
        ("tomorrow", timedelta(0)),
    ]
    for value, expected in cases:
        assert parse_retry_after(value, now=now) == expected


def test_http_error_retry_after_reads_header_case_insensitively():
    assert HTTPError(429, "rate limited", {"retry-after": "12"}).retry_after() == timedelta(
        seconds=12
    )
    assert HTTPError(503, "unavailable", {}).retry_after() == timedelta(0)
