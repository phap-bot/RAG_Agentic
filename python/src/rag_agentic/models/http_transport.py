"""Synchronous SSRF-aware HTTP transport for outbound model clients.

Behavior is ported from ``internal/utils/security.go`` (see the repository
LICENSE). DNS is pinned by ``security.dial_safe_socket``; TLS still verifies
the target hostname, and every redirect is checked before it is followed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from collections.abc import Callable
import gzip
import io
import http.client
import re
import socket
import ssl
from threading import Event, Lock, Thread, current_thread
import time
from urllib.parse import urljoin, urlsplit
from urllib.request import getproxies, proxy_bypass

from rag_agentic.models import security


@dataclass
class HTTPClientConfig:
    same_origin_redirects_only: bool = False
    timeout: float | None = 30.0
    max_redirects: int = 10
    disable_compression: bool = False
    # Optional transport hooks let a domain boundary use a stricter or
    # differently scoped policy without changing the model-client defaults.
    url_validator: Callable[[str], None] | None = None
    dial_socket: Callable[[str, int, float | None], socket.socket] | None = None


class HTTPError(Exception):
    def __init__(self, status: int, body: str, headers):
        self.status = status
        self.body = body
        self.headers = headers or {}
        super().__init__(f"API request failed with status {status}: {body}")

    def retry_after(self, *, now: datetime | None = None) -> timedelta:
        """Return the vendor's Retry-After delay, or zero if it is unusable."""
        value = next(
            (
                header_value
                for name, header_value in self.headers.items()
                if name.casefold() == "retry-after"
            ),
            "",
        )
        return parse_retry_after(value, now=now)


def parse_retry_after(value: str, *, now: datetime | None = None) -> timedelta:
    """Parse the seconds or HTTP-date forms accepted by Go's API endpoint."""
    value = value.strip()
    if not value:
        return timedelta(0)

    if re.fullmatch(r"[+-]?[0-9]+", value):
        seconds = int(value)
        if seconds <= 0 or not -(1 << 63) <= seconds < (1 << 63):
            return timedelta(0)
        nanoseconds = (seconds * 1_000_000_000) & ((1 << 64) - 1)
        if nanoseconds >= (1 << 63):
            nanoseconds -= 1 << 64
        return timedelta(microseconds=nanoseconds // 1_000)

    date_patterns = (
        re.compile(
            r"^(?P<weekday>[A-Za-z]{3}), \d{2} [A-Za-z]{3} \d{4} "
            r"\d{2}:\d{2}:\d{2} (?:[A-Za-z]{3,5}|[+-]\d{4})$"
        ),
        re.compile(
            r"^(?P<weekday>[A-Za-z]+), \d{2}-[A-Za-z]{3}-\d{2} "
            r"\d{2}:\d{2}:\d{2} (?:[A-Za-z]{3,5}|[+-]\d{4})$"
        ),
        re.compile(
            r"^(?P<weekday>[A-Za-z]{3}) [A-Za-z]{3} +\d{1,2} "
            r"\d{2}:\d{2}:\d{2} \d{4}$"
        ),
    )
    date_match = None
    for pattern in date_patterns:
        date_match = pattern.fullmatch(value)
        if date_match is not None:
            break
    if date_match is None:
        return timedelta(0)
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return timedelta(0)
    weekday = date_match.group("weekday")
    if retry_at.strftime("%a").casefold() != weekday[:3].casefold():
        return timedelta(0)
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    current_time = now or datetime.now(timezone.utc)
    if current_time.tzinfo is None:
        current_time = current_time.replace(tzinfo=timezone.utc)
    delay = retry_at - current_time
    return delay if delay > timedelta(0) else timedelta(0)


class HTTPConnectionPool:
    """Bounded idle HTTP connections shared by compatible model clients."""

    def __init__(
        self,
        *,
        max_idle_per_origin: int = 2,
        max_idle_connections: int = 100,
        idle_timeout_seconds: float = 90.0,
    ):
        self.max_idle_per_origin = max(0, max_idle_per_origin)
        self.max_idle_connections = max(0, max_idle_connections)
        self.idle_timeout_seconds = max(0.0, idle_timeout_seconds)
        self._connections: dict[tuple, list[tuple[float, http.client.HTTPConnection]]] = {}
        self._lock = Lock()

    def acquire(self, key: tuple, timeout: float | None) -> http.client.HTTPConnection | None:
        now = time.monotonic()
        with self._lock:
            idle = self._connections.get(key, [])
            while idle:
                released_at, connection = idle.pop()
                if now - released_at <= self.idle_timeout_seconds and connection.sock:
                    connection.timeout = timeout
                    connection.sock.settimeout(timeout)
                    if not idle:
                        self._connections.pop(key, None)
                    return connection
                connection.close()
            self._connections.pop(key, None)
        return None

    def release(self, key: tuple, connection: http.client.HTTPConnection) -> None:
        if (
            self.max_idle_per_origin == 0
            or self.max_idle_connections == 0
            or connection.sock is None
        ):
            connection.close()
            return
        with self._lock:
            idle = self._connections.setdefault(key, [])
            if len(idle) >= self.max_idle_per_origin:
                connection.close()
                return
            idle_count = sum(len(connections) for connections in self._connections.values())
            while idle_count >= self.max_idle_connections:
                oldest_key = min(
                    self._connections,
                    key=lambda candidate: self._connections[candidate][0][0],
                )
                _, oldest = self._connections[oldest_key].pop(0)
                oldest.close()
                idle_count -= 1
                if not self._connections[oldest_key]:
                    del self._connections[oldest_key]
                if oldest_key == key:
                    idle = self._connections.setdefault(key, [])
            idle.append((time.monotonic(), connection))


class HTTPResponse:
    def __init__(
        self,
        status: int,
        headers,
        body,
        connection,
        cancellation_monitor=None,
        connection_pool: HTTPConnectionPool | None = None,
        pool_key: tuple | None = None,
    ):
        self.status = status
        self.headers = headers
        self._body = body
        self._connection = connection
        self._cancellation_monitor = cancellation_monitor
        self._connection_pool = connection_pool
        self._pool_key = pool_key
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._cancellation_monitor is not None and self._cancellation_monitor.cancelled:
            raise RuntimeError("request canceled")
        try:
            return self._body.read(size)
        except OSError as exc:
            if self._cancellation_monitor is not None and self._cancellation_monitor.cancelled:
                raise RuntimeError("request canceled") from exc
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._cancellation_monitor is not None:
            self._cancellation_monitor.stop()
        reusable = (
            self._connection_pool is not None
            and self._pool_key is not None
            and self._body.isclosed()
            and not self._body.will_close
            and self._cancellation_monitor is None
        )
        try:
            self._body.close()
        finally:
            if reusable:
                self._connection_pool.release(self._pool_key, self._connection)
            else:
                self._connection.close()


class _GzipResponseBody:
    def __init__(self, response):
        self._response = response
        self._gzip = gzip.GzipFile(fileobj=response, mode="rb")

    def read(self, size: int = -1) -> bytes:
        return self._gzip.read(size)

    def isclosed(self) -> bool:
        return self._response.isclosed()

    @property
    def will_close(self) -> bool:
        return self._response.will_close

    def close(self) -> None:
        self._gzip.close()
        self._response.close()


class _CancellationMonitor:
    def __init__(self, connection, cancellation_event: Event):
        self.connection = connection
        self.connection_socket = connection.sock
        self.cancellation_event = cancellation_event
        self._stop = Event()
        self._thread = Thread(target=self._watch, daemon=True)
        self._thread.start()

    @property
    def cancelled(self) -> bool:
        return self.cancellation_event.is_set()

    def _watch(self) -> None:
        while not self._stop.wait(0.01):
            if self.cancelled:
                connection_socket = self.connection.sock or self.connection_socket
                if connection_socket is not None:
                    try:
                        connection_socket.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                self.connection.close()
                return

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not current_thread():
            self._thread.join(timeout=0.25)


class _CancellableSocketReader(io.RawIOBase):
    def __init__(self, connection_socket, cancellation_event: Event, poll_interval=0.05):
        super().__init__()
        self._socket = connection_socket
        self._socket_file = connection_socket.makefile("rb", buffering=0)
        self._cancellation_event = cancellation_event
        self._poll_interval = poll_interval
        self._original_timeout = connection_socket.gettimeout()
        connection_socket.settimeout(poll_interval)

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self._cancellation_event.is_set():
            try:
                size = self._socket_file.readinto(buffer)
            except socket.timeout:
                continue
            except OSError as exc:
                if self._cancellation_event.is_set():
                    raise RuntimeError("request canceled") from exc
                raise
            if not size:
                return 0
            return size
        raise RuntimeError("request canceled")

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._socket_file.close()
        except OSError:
            pass
        try:
            self._socket.settimeout(self._original_timeout)
        except OSError:
            pass
        super().close()


class _CancellableSocket:
    def __init__(self, connection_socket, cancellation_event: Event):
        self._socket = connection_socket
        self._cancellation_event = cancellation_event

    def makefile(self, mode="r", buffering=None, *, encoding=None, errors=None, newline=None):
        if mode != "rb":
            raise ValueError("cancellable HTTP socket only supports binary reads")
        raw = _CancellableSocketReader(self._socket, self._cancellation_event)
        return io.BufferedReader(raw, buffer_size=buffering or io.DEFAULT_BUFFER_SIZE)

    def __getattr__(self, name):
        return getattr(self._socket, name)


class SSRFHTTPClient:
    def __init__(
        self,
        config: HTTPClientConfig | None = None,
        *,
        ssl_context: ssl.SSLContext | None = None,
        connection_pool: HTTPConnectionPool | None = None,
    ):
        self.config = config or HTTPClientConfig()
        self.ssl_context = ssl_context or ssl.create_default_context()
        self.connection_pool = connection_pool

    def request(
        self,
        method: str,
        url: str,
        *,
        headers=None,
        body: bytes | None = None,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> HTTPResponse:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("request canceled")
        method = method.upper()
        timeout = self.config.timeout if timeout is None else timeout
        current_url = url
        current_headers = dict(headers or {})
        initial_url, initial_method, initial_body = url, method, body

        for redirect_count in range(self.config.max_redirects + 1):
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("request canceled")
            if self.config.url_validator is None:
                security.validate_url_for_ssrf(current_url)
            else:
                self.config.url_validator(current_url)
            auto_decompress = (
                not self.config.disable_compression
                and method != "HEAD"
                and not any(
                    name.casefold() == "range" and value
                    for name, value in current_headers.items()
                )
                and not any(
                    name.casefold() == "accept-encoding" and value
                    for name, value in current_headers.items()
                )
            )
            request_headers = dict(current_headers)
            if auto_decompress:
                request_headers["Accept-Encoding"] = "gzip"
            response = self._request_once(
                method,
                current_url,
                request_headers,
                body,
                timeout,
                cancellation_event=cancellation_event,
            )
            location = response.getheader("Location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                response_body, response_headers = _response_content(response, auto_decompress)
                if response.status < 200 or response.status >= 300:
                    try:
                        error_body = response_body.read(1 << 20).decode(
                            "utf-8", errors="replace"
                        )
                    except BaseException as exc:
                        _close_response(response)
                        if cancellation_event is not None and cancellation_event.is_set():
                            raise RuntimeError("request canceled") from exc
                        raise
                    if response_body is not response:
                        response_body.close()
                    _close_response(response)
                    raise HTTPError(response.status, error_body, response_headers)
                return HTTPResponse(
                    response.status,
                    response_headers,
                    response_body,
                    response._safe_connection,
                    response._cancellation_monitor,
                    response._connection_pool,
                    response._pool_key,
                )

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
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
        timeout: float,
        *,
        cancellation_event: Event | None = None,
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

        pool_key = (
            secure,
            connection_host.casefold(),
            connection_port,
            host.casefold() if secure else "",
            proxy.geturl() if proxy is not None else "",
            id(self.ssl_context) if secure else 0,
        )
        connection_pool = (
            self.connection_pool if cancellation_event is None else None
        )
        connection = (
            connection_pool.acquire(pool_key, timeout)
            if connection_pool is not None
            else None
        )
        reused = connection is not None
        if connection is None:
            connection = http.client.HTTPConnection(
                connection_host, connection_port, timeout=timeout
            )
        cancellation_monitor = None
        try:
            if not reused:
                if self.config.dial_socket is None:
                    connection.sock = security.dial_safe_socket(
                        connection_host, connection_port, timeout=timeout
                    )
                else:
                    connection.sock = self.config.dial_socket(
                        connection_host, connection_port, timeout
                    )
                if cancellation_event is not None:
                    cancellation_monitor = _CancellationMonitor(
                        connection, cancellation_event
                    )
                    if cancellation_event.is_set():
                        raise RuntimeError("request canceled")
                if proxy is not None and secure:
                    connection.set_tunnel(host, port)
                    connection._tunnel()
                if secure:
                    connection.sock = self.ssl_context.wrap_socket(
                        connection.sock, server_hostname=host
                    )
                if cancellation_event is not None:
                    connection.sock = _CancellableSocket(
                        connection.sock, cancellation_event
                    )
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            response._safe_connection = connection
            response._cancellation_monitor = cancellation_monitor
            response._connection_pool = connection_pool
            response._pool_key = pool_key
            return response
        except Exception as exc:
            if cancellation_monitor is not None:
                cancellation_monitor.stop()
            connection.close()
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("request canceled") from exc
            raise


def _same_origin(first: str, second: str) -> bool:
    a, b = urlsplit(first), urlsplit(second)
    return a.scheme.lower() == b.scheme.lower() and a.netloc.lower() == b.netloc.lower()


def _response_content(response, auto_decompress: bool):
    headers = dict(response.getheaders())
    content_encoding = next(
        (value for name, value in headers.items() if name.casefold() == "content-encoding"),
        "",
    )
    if auto_decompress and content_encoding.casefold() == "gzip":
        headers = {
            name: value
            for name, value in headers.items()
            if name.casefold() not in ("content-encoding", "content-length")
        }
        return _GzipResponseBody(response), headers
    return response, headers


def _close_response(response) -> None:
    monitor = getattr(response, "_cancellation_monitor", None)
    if monitor is not None:
        monitor.stop()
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
