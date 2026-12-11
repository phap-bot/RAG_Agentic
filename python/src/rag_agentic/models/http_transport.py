"""Synchronous SSRF-aware HTTP transport for outbound model clients.

Behavior is ported from ``internal/utils/security.go`` (see the repository
LICENSE). DNS is pinned by ``security.dial_safe_socket``; TLS still verifies
the target hostname, and every redirect is checked before it is followed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import io
import http.client
import re
import socket
import ssl
from threading import Event, Thread, current_thread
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


class HTTPResponse:
    def __init__(self, status: int, headers, body, connection, cancellation_monitor=None):
        self.status = status
        self.headers = headers
        self._body = body
        self._connection = connection
        self._cancellation_monitor = cancellation_monitor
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
        try:
            self._body.close()
        finally:
            self._connection.close()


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
            security.validate_url_for_ssrf(current_url)
            response = self._request_once(
                method,
                current_url,
                current_headers,
                body,
                timeout,
                cancellation_event=cancellation_event,
            )
            location = response.getheader("Location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                if response.status < 200 or response.status >= 300:
                    try:
                        error_body = response.read(1 << 20).decode(
                            "utf-8", errors="replace"
                        )
                    except BaseException as exc:
                        _close_response(response)
                        if cancellation_event is not None and cancellation_event.is_set():
                            raise RuntimeError("request canceled") from exc
                        raise
                    headers_out = dict(response.getheaders())
                    _close_response(response)
                    raise HTTPError(response.status, error_body, headers_out)
                return HTTPResponse(
                    response.status,
                    dict(response.getheaders()),
                    response,
                    response._safe_connection,
                    response._cancellation_monitor,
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

        connection = http.client.HTTPConnection(connection_host, connection_port, timeout=timeout)
        cancellation_monitor = None
        try:
            connection.sock = security.dial_safe_socket(connection_host, connection_port, timeout=timeout)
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
                connection.sock = self.ssl_context.wrap_socket(connection.sock, server_hostname=host)
            if cancellation_event is not None:
                connection.sock = _CancellableSocket(
                    connection.sock, cancellation_event
                )
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            response._safe_connection = connection
            response._cancellation_monitor = cancellation_monitor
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
