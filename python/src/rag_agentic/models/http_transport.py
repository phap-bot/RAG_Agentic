"""Synchronous SSRF-aware HTTP transport for outbound model clients.

Behavior is ported from ``internal/utils/security.go`` (see the repository
LICENSE). DNS is pinned by ``security.dial_safe_socket``; TLS still verifies
the target hostname, and every redirect is checked before it is followed.
"""

from __future__ import annotations

from dataclasses import dataclass
import http.client
import socket
import ssl
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

from rag_agentic.models import security


@dataclass
class HTTPClientConfig:
    same_origin_redirects_only: bool = False
    timeout: float | None = 30.0
    max_redirects: int = 10


class HTTPError(Exception):
    def __init__(self, status: int, body: str, headers):
        self.status = status
        self.body = body
        self.headers = headers
        super().__init__(f"API request failed with status {status}: {body}")


class HTTPResponse:
    def __init__(self, status: int, headers, body, connection):
        self.status = status
        self.headers = headers
        self._body = body
        self._connection = connection
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        return self._body.read(size)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._body.close()
        self._connection.close()


class SSRFHTTPClient:
    def __init__(self, config: HTTPClientConfig | None = None, *, ssl_context: ssl.SSLContext | None = None):
        self.config = config or HTTPClientConfig()
        self.ssl_context = ssl_context or ssl.create_default_context()

    def request(
        self,
        method: str,
        url: str,
        *,
        headers=None,
        body: bytes | None = None,
        timeout: float | None = None,
    ) -> HTTPResponse:
        method = method.upper()
        timeout = self.config.timeout if timeout is None else timeout
        current_url = url
        current_headers = dict(headers or {})
        initial_url, initial_method, initial_body = url, method, body

        for redirect_count in range(self.config.max_redirects + 1):
            security.validate_url_for_ssrf(current_url)
            response = self._request_once(method, current_url, current_headers, body, timeout)
            location = response.getheader("Location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                if response.status < 200 or response.status >= 300:
                    error_body = response.read(1 << 20).decode("utf-8", errors="replace")
                    headers_out = dict(response.getheaders())
                    _close_response(response)
                    raise HTTPError(response.status, error_body, headers_out)
                return HTTPResponse(response.status, dict(response.getheaders()), response, response._safe_connection)

            if redirect_count >= self.config.max_redirects:
                _close_response(response)
                raise ValueError(f"stopped after {self.config.max_redirects} redirects")
            next_url = urljoin(current_url, location)
            if self.config.same_origin_redirects_only and not _same_origin(initial_url, next_url):
                _close_response(response)
                raise ValueError("redirect blocked: cross-origin redirect is forbidden")
            if not _same_origin(initial_url, next_url):
                if initial_method not in ("GET", "HEAD") or initial_body is not None:
                    _close_response(response)
                    raise ValueError("redirect blocked: cross-origin request replay is forbidden")
                current_headers = {
                    key: value
                    for key, value in current_headers.items()
                    if key.lower() in ("accept", "accept-language", "user-agent")
                }
            _close_response(response)
            if response.status == 303 or (response.status in (301, 302) and method not in ("GET", "HEAD")):
                method, body = "GET", None
            current_url = next_url

        raise AssertionError("redirect loop exited without returning or raising")

    def _request_once(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
    ):
        parsed = urlsplit(url)
        host = parsed.hostname
        if not host:
            raise ValueError("outbound request blocked: request URL is required")
        secure = parsed.scheme.lower() == "https"
        port = parsed.port or (443 if secure else 80)
        proxy = _proxy_for(url, host)
        if proxy is None:
            connection_host, connection_port = host, port
            path = parsed.path or "/"
            if parsed.query:
                path += "?" + parsed.query
        else:
            if proxy.scheme.lower() != "http":
                raise ValueError("only HTTP proxies are supported")
            connection_host = proxy.hostname
            connection_port = proxy.port or 80
            path = url if not secure else (parsed.path or "/")
            if parsed.query and not secure:
                path += "?" + parsed.query

        connection = http.client.HTTPConnection(connection_host, connection_port, timeout=timeout)
        try:
            connection.sock = security.dial_safe_socket(connection_host, connection_port, timeout=timeout)
            if proxy is not None and secure:
                connection.set_tunnel(host, port)
                connection._tunnel()
            if secure:
                connection.sock = self.ssl_context.wrap_socket(connection.sock, server_hostname=host)
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            response._safe_connection = connection
            return response
        except Exception:
            connection.close()
            raise


def _same_origin(first: str, second: str) -> bool:
    a, b = urlsplit(first), urlsplit(second)
    return a.scheme.lower() == b.scheme.lower() and a.netloc.lower() == b.netloc.lower()


def _close_response(response) -> None:
    response.close()
    response._safe_connection.close()


def _proxy_for(url: str, host: str):
    if proxy_bypass(host):
        return None
    scheme = urlsplit(url).scheme.lower()
    proxy_url = getproxies().get(scheme)
    if not proxy_url:
        return None
    parsed = urlsplit(proxy_url if "://" in proxy_url else "http://" + proxy_url)
    if not parsed.hostname:
        return None
    return parsed
