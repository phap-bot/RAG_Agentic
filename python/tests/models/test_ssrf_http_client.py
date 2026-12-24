from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
from threading import Event, Thread

import pytest

from rag_agentic.models.security import set_ssrf_whitelist_from_raw
from rag_agentic.models.http_transport import HTTPClientConfig, HTTPError, SSRFHTTPClient
from rag_agentic.sandbox.http_transport import new_sandbox_http_client
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    UnsafeOutboundURLError,
)


class Server:
    def __init__(self, handler):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def server(handler):
    value = Server(handler)
    set_ssrf_whitelist_from_raw("127.0.0.1")
    return value


def test_request_follows_safe_redirect_and_returns_response_body():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/start":
                self.send_response(302)
                self.send_header("Location", "/answer")
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        response = SSRFHTTPClient().request("GET", srv.url + "/start")
        assert response.status == 200
        assert response.read() == b"ok"
        response.close()
    finally:
        srv.close()


def test_sandbox_http_client_uses_private_endpoint_policy_at_url_and_dial_time(monkeypatch):
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "false")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"sandbox-ok")

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        client = new_sandbox_http_client(OutboundURLPolicy(allow_private=True))
        response = client.request("GET", srv.url)
        assert response.read() == b"sandbox-ok"
        response.close()

        denied = new_sandbox_http_client(OutboundURLPolicy(allow_private=False))
        with pytest.raises(UnsafeOutboundURLError, match="is private"):
            denied.request("GET", srv.url)
    finally:
        srv.close()


def test_sandbox_http_client_revalidates_redirect_targets_before_connecting(monkeypatch):
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "false")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
            self.end_headers()

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        client = new_sandbox_http_client(OutboundURLPolicy(allow_private=True))
        with pytest.raises(UnsafeOutboundURLError, match="never routable"):
            client.request("GET", srv.url)
    finally:
        srv.close()


def test_cross_origin_redirect_strips_sensitive_headers():
    observed = {}

    class Destination(BaseHTTPRequestHandler):
        def do_GET(self):
            observed.update(self.headers)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            pass

    dest = server(Destination)

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", dest.url + "/land")
            self.end_headers()

        def log_message(self, *_args):
            pass

    origin = server(Origin)
    try:
        response = SSRFHTTPClient().request(
            "GET", origin.url + "/start", headers={"X-Auth-Token": "secret", "Accept": "text/plain"}
        )
        assert response.status == 200
        response.close()
        assert "X-Auth-Token" not in observed
        assert observed["Accept"] == "text/plain"
    finally:
        origin.close()
        dest.close()


def test_cross_origin_redirect_does_not_replay_post_body():
    class Destination(BaseHTTPRequestHandler):
        def do_POST(self):
            pytest.fail("cross-origin redirect replayed a POST")

        def log_message(self, *_args):
            pass

    dest = server(Destination)

    class Origin(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(302)
            self.send_header("Location", dest.url + "/land")
            self.end_headers()

        def log_message(self, *_args):
            pass

    origin = server(Origin)
    try:
        with pytest.raises(ValueError, match="cross-origin request replay is forbidden"):
            SSRFHTTPClient().request("POST", origin.url + "/start", body=b"prompt")
    finally:
        origin.close()
        dest.close()


def test_non_success_response_raises_http_error_with_body():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b"rate limited")

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        with pytest.raises(HTTPError, match="status 429") as caught:
            SSRFHTTPClient().request("GET", srv.url)
        assert caught.value.body == "rate limited"
    finally:
        srv.close()


def test_transport_negotiates_and_decompresses_gzip_responses():
    observed = {}
    compressed = gzip.compress(b'{"choices":[]}')

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            observed["accept_encoding"] = self.headers.get("Accept-Encoding")
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()
            self.wfile.write(compressed)

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        response = SSRFHTTPClient().request("GET", srv.url)
        assert response.read() == b'{"choices":[]}'
        assert "Content-Encoding" not in response.headers
        assert "Content-Length" not in response.headers
        assert observed["accept_encoding"] == "gzip"
        response.close()
    finally:
        srv.close()


def test_transport_decompresses_gzip_error_body_before_raising_http_error():
    compressed = gzip.compress(b"provider unavailable")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(503)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()
            self.wfile.write(compressed)

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        with pytest.raises(HTTPError, match="provider unavailable") as caught:
            SSRFHTTPClient().request("GET", srv.url)
        assert "Content-Encoding" not in caught.value.headers
        assert "Content-Length" not in caught.value.headers
    finally:
        srv.close()


def test_transport_respects_explicit_accept_encoding_without_decompressing():
    compressed = gzip.compress(b"wire bytes")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()
            self.wfile.write(compressed)

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        response = SSRFHTTPClient().request(
            "GET", srv.url, headers={"Accept-Encoding": "gzip"}
        )
        assert response.read() == compressed
        assert response.headers["Content-Encoding"] == "gzip"
        response.close()
    finally:
        srv.close()


@pytest.mark.parametrize(
    ("method", "headers"),
    [("HEAD", {}), ("GET", {"Range": "bytes=0-9"})],
)
def test_transport_does_not_auto_negotiate_gzip_for_head_or_range(method, headers):
    observed = []
    compressed = gzip.compress(b"range response")

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            observed.append(self.headers.get("Accept-Encoding"))
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()

        def do_GET(self):
            observed.append(self.headers.get("Accept-Encoding"))
            self.send_response(206)
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(compressed)))
            self.end_headers()
            self.wfile.write(compressed)

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        response = SSRFHTTPClient().request(method, srv.url, headers=headers)
        expected = b"" if method == "HEAD" else compressed
        assert response.read() == expected
        assert response.headers["Content-Encoding"] == "gzip"
        assert observed != ["gzip"]
        response.close()
    finally:
        srv.close()


def test_transport_can_disable_automatic_compression():
    observed = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            observed["accept_encoding"] = self.headers.get("Accept-Encoding")
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        response = SSRFHTTPClient(
            HTTPClientConfig(disable_compression=True)
        ).request("GET", srv.url)
        assert response.read() == b"ok"
        assert observed["accept_encoding"] != "gzip"
        response.close()
    finally:
        srv.close()


def test_redirect_count_is_limited():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", f"/hop{int(self.path[4:] or '0') + 1}")
            self.end_headers()

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        client = SSRFHTTPClient(HTTPClientConfig(max_redirects=2))
        with pytest.raises(ValueError, match="stopped after 2 redirects"):
            client.request("GET", srv.url + "/hop0")
    finally:
        srv.close()


def test_redirect_target_is_revalidated_before_contacting_it():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", "http://169.254.169.254/latest/meta-data")
            self.end_headers()

        def log_message(self, *_args):
            pass

    srv = server(Handler)
    try:
        with pytest.raises(ValueError, match="direct IP address access is not allowed"):
            SSRFHTTPClient().request("GET", srv.url + "/start")
    finally:
        srv.close()


def test_same_origin_only_policy_rejects_cross_origin_redirect():
    class Destination(BaseHTTPRequestHandler):
        def do_GET(self):
            pytest.fail("cross-origin redirect was followed")

        def log_message(self, *_args):
            pass

    dest = server(Destination)

    class Origin(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            self.send_header("Location", dest.url + "/land")
            self.end_headers()

        def log_message(self, *_args):
            pass

    origin = server(Origin)
    try:
        client = SSRFHTTPClient(HTTPClientConfig(same_origin_redirects_only=True))
        with pytest.raises(ValueError, match="cross-origin redirect is forbidden"):
            client.request("GET", origin.url + "/start")
    finally:
        origin.close()
        dest.close()


def test_cancellation_interrupts_an_inflight_response_read():
    started = Event()
    finish_response = Event()
    cancellation = Event()
    outcome = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            started.set()
            finish_response.wait(timeout=5)
            try:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    srv = server(Handler)

    def request():
        try:
            response = SSRFHTTPClient().request(
                "POST",
                srv.url,
                body=b"payload",
                timeout=10,
                cancellation_event=cancellation,
            )
            outcome.append(response.read())
            response.close()
        except BaseException as exc:
            outcome.append(exc)

    worker = Thread(target=request, daemon=True)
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
        finish_response.set()
        worker.join(timeout=2)
        srv.close()


def test_cancellation_interrupts_an_inflight_response_body_read():
    headers_sent = Event()
    finish_response = Event()
    cancellation = Event()
    outcome = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Length", "64")
            self.end_headers()
            self.wfile.write(b"partial")
            self.wfile.flush()
            headers_sent.set()
            finish_response.wait(timeout=5)
            try:
                self.wfile.write(b"x" * 57)
            except OSError:
                pass

        def log_message(self, *_args):
            pass

    srv = server(Handler)

    def request():
        try:
            response = SSRFHTTPClient().request(
                "POST",
                srv.url,
                body=b"payload",
                timeout=10,
                cancellation_event=cancellation,
            )
            outcome.append(response.read())
            response.close()
        except BaseException as exc:
            outcome.append(exc)

    worker = Thread(target=request, daemon=True)
    worker.start()
    try:
        assert headers_sent.wait(timeout=2)
        cancellation.set()
        worker.join(timeout=1)

        assert not worker.is_alive()
        assert len(outcome) == 1
        assert isinstance(outcome[0], RuntimeError)
        assert "request canceled" in str(outcome[0])
    finally:
        finish_response.set()
        worker.join(timeout=2)
        srv.close()
