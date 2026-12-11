"""Read image bytes from provider storage, legacy local files, or HTTP(S)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from threading import Event
from typing import Any, Protocol
from urllib.parse import urlsplit

from rag_agentic.application.temporary_document_parse import (
    FileService,
    max_file_size_bytes,
)
from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient

_DEFAULT_HTTP_TIMEOUT_SECONDS = 60
_DEFAULT_HTTP_CLIENT = SSRFHTTPClient(
    HTTPClientConfig(timeout=_DEFAULT_HTTP_TIMEOUT_SECONDS, max_redirects=10)
)
_PROVIDER_SCHEMES = {"local", "minio", "cos", "tos", "s3", "oss", "ks3", "obs", "dummy"}
_RESOURCE_HANDLE_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
)


class ImageHTTPResponse(Protocol):
    status: int
    headers: Mapping[str, Any]

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...


class ImageHTTPClient(Protocol):
    def request(
        self,
        method: str,
        url: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> ImageHTTPResponse: ...


def read_image_bytes(
    payload: Mapping[str, Any],
    *,
    file_service: FileService | None,
    http_client: ImageHTTPClient | None = None,
    max_file_bytes: int | None = None,
    cancellation_event: Event | None = None,
) -> bytes:
    """Mirror Go's readImageBytes routing and bounded SSRF-safe HTTP fetch.

    A recognized ``resource://`` or provider URL is always read through the
    storage adapter. Storage errors never fall through to HTTP. The deprecated
    local path is attempted only for non-stored URLs, then HTTP(S) is fetched
    through the repository's SSRF-aware transport with redirect checks.
    """
    image_url = _string_field(payload.get("image_url"))
    local_path = _string_field(payload.get("image_local_path"))
    if _is_stored_image_url(image_url):
        if file_service is None:
            raise RuntimeError(f"no file service available for {image_url}")
        try:
            source = file_service.get_file(image_url)
        except Exception as error:
            raise RuntimeError(f"file service get {image_url}: {error}") from error
        try:
            try:
                data = source.read()
            except Exception as error:
                raise RuntimeError(f"read {image_url}: {error}") from error
            return data if isinstance(data, bytes) else bytes(data)
        finally:
            try:
                source.close()
            except Exception:
                pass

    if local_path:
        try:
            return Path(local_path).read_bytes()
        except OSError:
            pass

    limit = max_file_size_bytes() if max_file_bytes is None else max_file_bytes
    if limit < 0:
        raise ValueError("max_file_bytes must be non-negative")
    client = http_client or _DEFAULT_HTTP_CLIENT
    try:
        response = client.request(
            "GET",
            image_url,
            timeout=_DEFAULT_HTTP_TIMEOUT_SECONDS,
            cancellation_event=cancellation_event,
        )
    except Exception as error:
        raise RuntimeError(f"download {image_url}: {error}") from error

    try:
        if response.status != 200:
            raise RuntimeError(f"download {image_url}: HTTP {response.status}")
        content_length = _content_length(response.headers)
        if content_length is not None and content_length > limit:
            raise RuntimeError(
                f"download {image_url}: size exceeds limit of {limit} bytes (MAX_FILE_SIZE_MB)"
            )
        return _read_limited_body(response, limit, image_url)
    finally:
        try:
            response.close()
        except Exception:
            pass


def _is_stored_image_url(image_url: str) -> bool:
    if _is_resource_reference(image_url):
        return True
    return _provider_scheme(image_url) in _PROVIDER_SCHEMES


def _is_resource_reference(image_url: str) -> bool:
    reference = image_url.strip()
    if not reference.startswith("resource://"):
        return False
    handle = reference[len("resource://") :]
    return len(handle) == 22 and all(char in _RESOURCE_HANDLE_CHARS for char in handle)


def _provider_scheme(image_url: str) -> str:
    candidate = image_url
    if candidate.startswith("storage://"):
        _, separator, candidate = candidate[len("storage://") :].partition("/")
        if not separator:
            return ""
    scheme = urlsplit(candidate).scheme.lower()
    return scheme if scheme in _PROVIDER_SCHEMES else ""


def _content_length(headers: Mapping[str, Any]) -> int | None:
    value = next(
        (value for key, value in headers.items() if str(key).lower() == "content-length"),
        None,
    )
    try:
        length = int(value)
    except (TypeError, ValueError):
        return None
    return length if length >= 0 else None


def _read_limited_body(response: ImageHTTPResponse, limit: int, image_url: str) -> bytes:
    body = bytearray()
    while len(body) <= limit:
        size = min(64 * 1024, limit + 1 - len(body))
        try:
            chunk = response.read(size)
        except Exception as error:
            raise RuntimeError(f"download {image_url}: read body: {error}") from error
        if not chunk:
            return bytes(body)
        body.extend(chunk)
        if len(body) > limit:
            raise RuntimeError(
                f"download {image_url}: size exceeds limit of {limit} bytes (MAX_FILE_SIZE_MB)"
            )
    return bytes(body)


def _string_field(value: Any) -> str:
    return value if isinstance(value, str) else ""
