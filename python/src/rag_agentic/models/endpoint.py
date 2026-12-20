"""Shared authenticated HTTP endpoint contract for model protocol clients.

Ported from ``internal/models/api/endpoint.go`` (see the repository LICENSE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import posixpath
import time
from threading import Event
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

from rag_agentic.models.http_transport import HTTPClientConfig, HTTPError, HTTPResponse, SSRFHTTPClient
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.models.usage_observer import before_model_retry


AuthFunc = Callable[[dict[str, str], bytes], None]
MAX_RESPONSE_BYTES = 64 << 20

_RESERVED_HEADERS = frozenset(
    {
        "authorization", "api-key", "x-api-key", "x-goog-api-key", "content-type",
        "content-length", "accept-encoding", "host", "connection", "transfer-encoding",
    }
)


@dataclass
class PreparedRequest:
    method: str
    url: str
    headers: dict[str, str]
    body: bytes


class TransportError(OSError):
    def __init__(self, op: str, cause: BaseException):
        self.op = op
        self.cause = cause
        super().__init__(f"{op}: {cause}")


class ResponseTooLargeError(ValueError):
    """A complete provider reply exceeded the non-streaming response cap."""


def read_response_capped(body, limit: int = 0) -> bytes:
    """Read a whole response up to the cap, refusing oversized bodies."""
    if limit <= 0:
        limit = MAX_RESPONSE_BYTES
    data = bytearray()
    while len(data) <= limit:
        chunk = body.read(min(64 << 10, limit + 1 - len(data)))
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > limit:
            raise ResponseTooLargeError(f"response exceeds maximum size ({limit} bytes)")
    return bytes(data)


@dataclass(frozen=True)
class RetryPolicy:
    """Retry budget for outbound model calls; zero value means one try."""

    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 10.0

    def delay(self, attempt: int) -> float:
        if self.base_delay_seconds <= 0:
            return 0.0
        delay = self.base_delay_seconds * (2 ** max(0, attempt - 1))
        if self.max_delay_seconds > 0:
            delay = min(delay, self.max_delay_seconds)
        return delay


def encode_multipart(
    fields: Sequence[tuple[str, str]],
    *,
    file_field: str,
    file_name: str,
    file_data: bytes,
    boundary: str | None = None,
) -> tuple[bytes, str]:
    """Encode one file and ordered text fields as a reusable multipart body."""
    boundary = boundary or "rag-agentic-" + uuid4().hex
    delimiter = boundary.encode("ascii")
    safe_name = posixpath.basename(file_name.replace("\\", "/")) or "audio.mp3"
    chunks = [
        b"--" + delimiter + b"\r\n",
        (
            'Content-Disposition: form-data; name="'
            + _quote_disposition(file_field)
            + '"; filename="'
            + _quote_disposition(safe_name)
            + '"\r\n\r\n'
        ).encode("utf-8"),
        file_data,
        b"\r\n",
    ]
    for name, value in fields:
        chunks.extend(
            (
                b"--" + delimiter + b"\r\n",
                (
                    'Content-Disposition: form-data; name="'
                    + _quote_disposition(name)
                    + '"\r\n\r\n'
                    + value
                    + "\r\n"
                ).encode("utf-8"),
            )
        )
    chunks.append(b"--" + delimiter + b"--\r\n")
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def _quote_disposition(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "")


@dataclass
class Endpoint:
    base_url: str = ""
    url: str = ""
    query: Mapping[str, str] = field(default_factory=dict)
    model: str = ""
    model_id: str = ""
    auth: AuthFunc | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    deployment_secret_origin: str = ""
    deployment_auth: bool = False
    deployment_header_keys: set[str] = field(default_factory=set)
    client: SSRFHTTPClient | None = None
    user_agent: str = "WeKnora"

    def resolve(self, default_path: str) -> str:
        target = self.url or self.base_url.rstrip("/") + default_path
        if not self.query:
            return target
        parts = urlsplit(target)
        query = parse_qsl(parts.query, keep_blank_values=True)
        query.extend(self.query.items())
        return urlunsplit(
            (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
        )

    def new_request(
        self,
        url: str,
        body: Any,
        *,
        stream: bool = False,
        session_id: str | None = None,
    ) -> PreparedRequest:
        try:
            data = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"marshal request: {exc}") from exc
        return self.new_encoded_request(
            url,
            data,
            "application/json",
            stream=stream,
            session_id=session_id,
        )

    def new_encoded_request(
        self,
        url: str,
        body: bytes,
        content_type: str,
        *,
        stream: bool = False,
        session_id: str | None = None,
    ) -> PreparedRequest:
        """Prepare pre-encoded bytes with the endpoint's shared auth and SSRF policy."""
        try:
            validate_url_for_ssrf(url)
        except ValueError as exc:
            raise ValueError(f"endpoint SSRF check failed: {exc}") from exc

        headers = {"Content-Type": content_type}
        origin_allowed = not self.deployment_secret_origin or same_url_origin(url, self.deployment_secret_origin)
        if self.auth is not None and (not self.deployment_auth or origin_allowed):
            self.auth(headers, body)
        custom_headers = self.headers
        if not origin_allowed and self.deployment_header_keys:
            secret_keys = {key.lower() for key in self.deployment_header_keys}
            custom_headers = {key: value for key, value in self.headers.items() if key.lower() not in secret_keys}
        for key, value in custom_headers.items():
            name = key.strip()
            if name and name.lower() not in _RESERVED_HEADERS:
                headers[name] = value
        headers["User-Agent"] = self.user_agent or "WeKnora"
        if stream:
            headers["Accept"] = "text/event-stream"
        for key in tuple(headers):
            if key.lower() == "x-conversation-id":
                del headers[key]
        if not session_id:
            from rag_agentic.models.chat_langfuse import current_llm_usage_attribution

            session_id = current_llm_usage_attribution()[0]
        if session_id:
            headers["X-Conversation-ID"] = session_id
        return PreparedRequest("POST", url, headers, body)

    def do(
        self,
        request: PreparedRequest,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> HTTPResponse:
        client = self.client or SSRFHTTPClient(HTTPClientConfig(timeout=30))
        try:
            kwargs = {
                "headers": request.headers,
                "body": request.body,
                "timeout": timeout,
            }
            if cancellation_event is not None:
                kwargs["cancellation_event"] = cancellation_event
            return client.request(request.method, request.url, **kwargs)
        except HTTPError:
            raise
        except OSError as exc:
            raise TransportError("send request", exc) from exc

    def post_json(
        self,
        url_or_path: str,
        body: Any,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> HTTPResponse:
        url = url_or_path if "://" in url_or_path else self.resolve(url_or_path)
        return self.do(
            self.new_request(url, body, stream=False),
            timeout=timeout,
            cancellation_event=cancellation_event,
        )

    def post_json_with_retry(
        self,
        url_or_path: str,
        body: Any,
        *,
        retry: RetryPolicy | None = None,
        label: str = "request",
        timeout: float | None = None,
        cancellation_event: Event | None = None,
        allow_array_response: bool = False,
        retryable_statuses: frozenset[int] | set[int] = frozenset(),
    ) -> dict[str, Any] | list[Any]:
        """Post JSON, retrying transport failures and decoding a complete reply.

        Malformed JSON and vendor rejections are terminal unless a protocol
        explicitly marks particular HTTP statuses as retryable.
        """
        def send() -> HTTPResponse:
            kwargs = {"timeout": timeout}
            if cancellation_event is not None:
                kwargs["cancellation_event"] = cancellation_event
            return self.post_json(url_or_path, body, **kwargs)

        return self._with_retry(
            send,
            retry=retry,
            label=label,
            cancellation_event=cancellation_event,
            allow_array_response=allow_array_response,
            retryable_statuses=retryable_statuses,
        )

    def post_multipart_with_retry(
        self,
        url_or_path: str,
        body: bytes,
        content_type: str,
        *,
        retry: RetryPolicy | None = None,
        label: str = "request",
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> dict[str, Any]:
        """Post a pre-encoded multipart body, retrying transport errors only."""
        if not content_type.startswith("multipart/"):
            raise ValueError(f'{label}: not a multipart content type: "{content_type}"')
        url = url_or_path if "://" in url_or_path else self.resolve(url_or_path)
        return self._with_retry(
            lambda: self.do(
                self.new_encoded_request(url, body, content_type),
                timeout=timeout,
                cancellation_event=cancellation_event,
            ),
            retry=retry,
            label=label,
            cancellation_event=cancellation_event,
            allow_array_response=False,
            retryable_statuses=frozenset(),
        )

    def _with_retry(
        self,
        send: Callable[[], HTTPResponse],
        *,
        retry: RetryPolicy | None,
        label: str,
        cancellation_event: Event | None,
        allow_array_response: bool,
        retryable_statuses: frozenset[int] | set[int],
    ) -> dict[str, Any] | list[Any]:
        policy = retry or RetryPolicy()
        max_retries = max(0, policy.max_retries)
        last_error: TransportError | None = None
        for attempt in range(max_retries + 1):
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("request canceled")
            if attempt:
                delay = policy.delay(attempt)
                if cancellation_event is not None:
                    if cancellation_event.wait(delay):
                        raise RuntimeError("request canceled")
                elif delay:
                    time.sleep(delay)
                before_model_retry(last_error)
            try:
                response = send()
                try:
                    try:
                        raw = read_response_capped(response)
                        _validate_response_length(response, raw)
                    except (OSError, http.client.IncompleteRead) as exc:
                        raise TransportError("read response", exc) from exc
                finally:
                    try:
                        response.close()
                    except OSError:
                        pass
                if cancellation_event is not None and cancellation_event.is_set():
                    raise RuntimeError("request canceled")
                try:
                    decoded = json.loads(raw)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"decode response: {exc}") from exc
                if not isinstance(decoded, dict) and not (
                    allow_array_response and isinstance(decoded, list)
                ):
                    expected = "an object or array" if allow_array_response else "an object"
                    raise ValueError(f"decode response: JSON response must be {expected}")
                return decoded
            except TransportError as exc:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise RuntimeError("request canceled") from exc
                last_error = exc
            except HTTPError as exc:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise RuntimeError("request canceled") from exc
                if attempt >= max_retries or exc.status not in retryable_statuses:
                    raise

        assert last_error is not None
        raise TransportError(label, last_error) from last_error


def _validate_response_length(response: HTTPResponse, body: bytes) -> None:
    """Reject a silently truncated body when the server declared its size."""
    headers = getattr(response, "headers", {})
    content_length = next(
        (
            value
            for name, value in headers.items()
            if name.lower() == "content-length"
        ),
        None,
    )
    if content_length is None:
        return
    try:
        expected = int(content_length)
    except (TypeError, ValueError):
        return
    if expected >= 0 and len(body) < expected:
        raise http.client.IncompleteRead(body, expected - len(body))


def bearer_auth(api_key: str) -> AuthFunc:
    def apply(headers: dict[str, str], _body: bytes) -> None:
        if api_key:
            headers["Authorization"] = "Bearer " + api_key

    return apply


def header_auth(header: str, api_key: str) -> AuthFunc:
    def apply(headers: dict[str, str], _body: bytes) -> None:
        if api_key:
            headers[header] = api_key

    return apply


def no_auth() -> AuthFunc:
    def apply(_headers: dict[str, str], _body: bytes) -> None:
        return None

    return apply


def same_url_origin(first: str, second: str) -> bool:
    try:
        a, b = urlsplit(first), urlsplit(second)
        scheme_a, scheme_b = a.scheme.lower(), b.scheme.lower()
        host_a, host_b = (a.hostname or "").lower(), (b.hostname or "").lower()
        if scheme_a not in ("http", "https") or scheme_a != scheme_b or not host_a or host_a != host_b:
            return False
        port_a = a.port or (443 if scheme_a == "https" else 80)
        port_b = b.port or (443 if scheme_b == "https" else 80)
        return port_a == port_b
    except ValueError:
        return False
