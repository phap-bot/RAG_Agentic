"""HTTP/JSON document-reader adapter.

This is the Python counterpart of Go's ``HTTPDocumentReader``.  It shares the
domain request/result dataclasses with the gRPC adapter and keeps outbound
URL validation at both construction and request time.
"""

from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import os
import socket
import threading
from typing import Any, Optional
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPConnection
from urllib3.connection import HTTPSConnection
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.connectionpool import HTTPSConnectionPool
from urllib3.poolmanager import PoolManager
from urllib3.poolmanager import SSL_KEYWORDS

from docreader.utils.ssrf import is_ssrf_safe_url

from .domain_reader import (
    DocReaderError,
    ImageRef,
    ParserEngineInfo,
    ReadRequest,
    ReadResult,
    _source_blocks_from_wire,
)


class DocReaderHTTPError(DocReaderError):
    """HTTP transport, status, or response decoding failure."""


def _validated_ip_for_host(host: str, scheme: str, port: int) -> str:
    """Resolve one already-validated origin and return the dial target.

    Re-validating immediately before pool creation closes the DNS-rebinding
    window between the adapter's URL check and socket creation.  The original
    hostname remains on the urllib3 connection so HTTPS certificate/SNI
    handling is unchanged.
    """

    url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    safe, reason = is_ssrf_safe_url(f"{scheme}://{url_host}:{port}")
    if not safe:
        raise requests.ConnectionError(f"outbound request blocked by SSRF policy: {reason}")
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass

    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    for info in infos:
        sockaddr = info[4]
        if sockaddr:
            return sockaddr[0]
    raise requests.ConnectionError(f"DNS resolution returned no addresses for {host}")


class _PinnedHTTPConnection(HTTPConnection):
    def __init__(self, *args, pinned_ip: Optional[str] = None, **kwargs):
        self._pinned_ip = pinned_ip
        super().__init__(*args, **kwargs)

    def _new_conn(self):
        original_dns_host = self._dns_host
        self._dns_host = self._pinned_ip or original_dns_host
        try:
            return super()._new_conn()
        finally:
            self._dns_host = original_dns_host


class _PinnedHTTPSConnection(HTTPSConnection):
    def __init__(self, *args, pinned_ip: Optional[str] = None, **kwargs):
        self._pinned_ip = pinned_ip
        super().__init__(*args, **kwargs)

    def _new_conn(self):
        original_dns_host = self._dns_host
        self._dns_host = self._pinned_ip or original_dns_host
        try:
            return super()._new_conn()
        finally:
            self._dns_host = original_dns_host


class _PinnedHTTPConnectionPool(HTTPConnectionPool):
    ConnectionCls = _PinnedHTTPConnection

    def __init__(self, *args, pinned_ip: Optional[str] = None, **kwargs):
        super().__init__(*args, pinned_ip=pinned_ip, **kwargs)


class _PinnedHTTPSConnectionPool(HTTPSConnectionPool):
    ConnectionCls = _PinnedHTTPSConnection

    def __init__(self, *args, pinned_ip: Optional[str] = None, **kwargs):
        super().__init__(*args, pinned_ip=pinned_ip, **kwargs)


class _PinnedPoolManager(PoolManager):
    """Pool manager that pins each newly-created pool to a checked IP."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pool_classes_by_scheme = {
            "http": _PinnedHTTPConnectionPool,
            "https": _PinnedHTTPSConnectionPool,
        }

    def _new_pool(self, scheme, host, port, request_context=None):
        context = dict(request_context or {})
        for key in ("scheme", "host", "port"):
            context.pop(key, None)
        if scheme == "http":
            for key in SSL_KEYWORDS:
                context.pop(key, None)
        pinned_ip = _validated_ip_for_host(host, scheme, port)
        return self.pool_classes_by_scheme[scheme](
            host,
            port,
            pinned_ip=pinned_ip,
            **context,
        )


class _PinnedHTTPAdapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        self.poolmanager = _PinnedPoolManager(
            num_pools=connections,
            maxsize=maxsize,
            block=block,
            **pool_kwargs,
        )


class HTTPDocumentReader:
    """Transport-agnostic document reader backed by HTTP/JSON."""

    PATH_READ = "/read"
    PATH_LIST_ENGINES = "/list-engines"
    DEFAULT_TIMEOUT = 5 * 60
    MAX_REDIRECTS = 10
    MAX_CONTROL_RESPONSE_BYTES = 16 << 20
    MAX_RESULT_RESPONSE_BYTES = 1 << 30
    MAX_ERROR_PREVIEW_BYTES = 4 << 10
    RESPONSE_CHUNK_BYTES = 64 << 10

    def __init__(
        self,
        base_url: str = "",
        *,
        timeout: float = DEFAULT_TIMEOUT,
        session: Optional[requests.Session] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._base_url = self._normalize_base_url(
            base_url, self._default_scheme("")
        )
        self._timeout = timeout
        self._session = session or requests.Session()
        self._owns_session = session is None
        if self._owns_session:
            self._session.trust_env = False
            adapter = _PinnedHTTPAdapter(max_retries=0)
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)
        if self._base_url:
            self._validate_url(self._base_url)

    @staticmethod
    def _default_scheme(current_base_url: str) -> str:
        if current_base_url.strip().lower().startswith("https://"):
            return "https"
        if os.getenv("DOCREADER_TRANSPORT", "").strip().lower() == "https":
            return "https"
        return "http"

    @staticmethod
    def _normalize_base_url(base_url: str, default_scheme: str = "http") -> str:
        base_url = base_url.strip()
        if not base_url:
            return ""
        if not default_scheme:
            default_scheme = "http"
        if "://" not in base_url:
            base_url = f"{default_scheme}://{base_url}"
        scheme_end = base_url.find("://")
        return base_url[: scheme_end + 3] + base_url[scheme_end + 3 :].rstrip("/")

    @staticmethod
    def _validate_url(url: str) -> None:
        if len(url) > 2048:
            raise DocReaderHTTPError(
                "docreader address failed SSRF validation: URL exceeds maximum length"
            )
        safe, reason = is_ssrf_safe_url(url)
        if not safe:
            raise DocReaderHTTPError(f"docreader address failed SSRF validation: {reason}")

    def _base(self) -> str:
        with self._lock:
            return self._base_url

    def reconnect(self, addr: str) -> None:
        normalized = self._normalize_base_url(addr, self._default_scheme(self._base()))
        if not normalized:
            raise DocReaderHTTPError("docreader address cannot be empty")
        self._validate_url(normalized)
        try:
            self._list_engines_at(normalized, None, timeout=5.0)
        except DocReaderHTTPError as exc:
            raise DocReaderHTTPError(f"docreader probe failed: {exc}") from exc
        with self._lock:
            self._base_url = normalized

    def is_connected(self) -> bool:
        return bool(self._base())

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    @staticmethod
    def _read_request_payload(request: ReadRequest) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if request.parser_engine:
            config["parser_engine"] = request.parser_engine
        if request.parser_engine_overrides:
            config["parser_engine_overrides"] = dict(request.parser_engine_overrides)

        payload: dict[str, Any] = {"config": config}
        for field in ("file_name", "file_type", "url", "title", "request_id"):
            value = getattr(request, field)
            if value:
                payload[field] = value
        if request.file_content:
            payload["file_content"] = base64.b64encode(request.file_content).decode("ascii")
        return payload

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        operation: str,
        *,
        timeout: Optional[float] = None,
        base_url: Optional[str] = None,
    ) -> dict[str, Any]:
        base = self._base() if base_url is None else base_url
        if not base:
            raise DocReaderHTTPError("docreader service not connected")
        self._validate_url(base)
        url = urljoin(base + "/", path.lstrip("/"))
        self._validate_url(url)
        request_timeout = self._timeout if timeout is None else timeout

        try:
            response = self._session.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=request_timeout,
                allow_redirects=False,
                stream=True,
            )
        except requests.RequestException as exc:
            raise DocReaderHTTPError(f"http {operation} failed: {exc}") from exc

        try:
            redirects = 0
            origin = urlsplit(url)
            while response.is_redirect or response.is_permanent_redirect:
                redirects += 1
                if redirects > self.MAX_REDIRECTS:
                    raise DocReaderHTTPError(
                        f"http {operation} failed: stopped after {self.MAX_REDIRECTS} redirects"
                    )
                location = response.headers.get("Location")
                if not location:
                    raise DocReaderHTTPError(
                        f"http {operation} failed: redirect has no Location header"
                    )
                url = urljoin(url, location)
                redirect = urlsplit(url)
                if (redirect.scheme.lower(), redirect.netloc.lower()) != (
                    origin.scheme.lower(),
                    origin.netloc.lower(),
                ):
                    raise DocReaderHTTPError(
                        f"http {operation} failed: cross-origin redirect is forbidden"
                    )
                self._validate_url(url)
                response.close()
                try:
                    response = self._session.post(
                        url,
                        json=payload,
                        headers={"Content-Type": "application/json"},
                        timeout=request_timeout,
                        allow_redirects=False,
                        stream=True,
                    )
                except requests.RequestException as exc:
                    raise DocReaderHTTPError(f"http {operation} failed: {exc}") from exc

            if response.status_code != 200:
                preview = self._read_error_preview(response)
                raise DocReaderHTTPError(
                    f"http {operation} status {response.status_code}: {preview}"
                )

            limit = (
                self.MAX_RESULT_RESPONSE_BYTES
                if operation == "read"
                else self.MAX_CONTROL_RESPONSE_BYTES
            )
            body = self._read_capped_response(response, limit, operation)
        except requests.RequestException as exc:
            raise DocReaderHTTPError(f"http {operation} failed: {exc}") from exc
        finally:
            response.close()

        try:
            decoded = json.loads(body)
        except (ValueError, requests.RequestException) as exc:
            raise DocReaderHTTPError(f"http decode {operation} response: {exc}") from exc
        if not isinstance(decoded, dict):
            raise DocReaderHTTPError(f"http decode {operation} response: expected object")
        return decoded

    @classmethod
    def _read_capped_response(cls, response, limit: int, operation: str) -> bytes:
        body = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=cls.RESPONSE_CHUNK_BYTES):
                if not chunk:
                    continue
                remaining = limit - len(body)
                if len(chunk) > remaining:
                    body.extend(chunk[: remaining + 1])
                    raise DocReaderHTTPError(
                        f"http {operation} response: response exceeds maximum size ({limit} bytes)"
                    )
                body.extend(chunk)
        except requests.RequestException as exc:
            raise DocReaderHTTPError(f"http {operation} response: {exc}") from exc
        return bytes(body)

    @classmethod
    def _read_error_preview(cls, response) -> str:
        preview = bytearray()
        try:
            for chunk in response.iter_content(chunk_size=cls.MAX_ERROR_PREVIEW_BYTES):
                if not chunk:
                    continue
                remaining = cls.MAX_ERROR_PREVIEW_BYTES - len(preview)
                preview.extend(chunk[:remaining])
                if len(chunk) > remaining or len(preview) >= cls.MAX_ERROR_PREVIEW_BYTES:
                    break
        except requests.RequestException:
            pass
        return bytes(preview).decode("utf-8", errors="replace")

    @staticmethod
    def _decode_image_data(value: Any) -> bytes:
        if value in (None, ""):
            return b""
        if not isinstance(value, str):
            raise DocReaderHTTPError("http decode read response: image_data is not base64 text")
        try:
            return base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise DocReaderHTTPError("http decode read response: invalid image_data") from exc

    @classmethod
    def _read_result_from_json(cls, response: dict[str, Any]) -> ReadResult:
        image_values = response.get("image_refs") or []
        if not isinstance(image_values, list):
            raise DocReaderHTTPError("http decode read response: image_refs is not a list")
        image_refs = []
        for image in image_values:
            if not isinstance(image, dict):
                raise DocReaderHTTPError(
                    "http decode read response: image_refs entry is not an object"
                )
            image_refs.append(
                ImageRef(
                    filename=str(image.get("filename", "")),
                    original_ref=str(image.get("original_ref", "")),
                    mime_type=str(image.get("mime_type", "")),
                    storage_key=str(image.get("storage_key", "")),
                    image_data=cls._decode_image_data(image.get("image_data")),
                )
            )
        metadata = response.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise DocReaderHTTPError("http decode read response: metadata is not an object")
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items()):
            raise DocReaderHTTPError("http decode read response: metadata values are not strings")
        source_blocks = response.get("source_blocks") or []
        if not isinstance(source_blocks, list):
            raise DocReaderHTTPError(
                "http decode read response: source_blocks is not a list"
            )
        return ReadResult(
            markdown_content=str(response.get("markdown_content", "")),
            image_refs=image_refs or None,
            image_dir_path=str(response.get("image_dir_path", "")),
            metadata=dict(metadata),
            error=str(response.get("error", "")),
            source_blocks=_source_blocks_from_wire(source_blocks),
        )

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        response = self._post_json(
            self.PATH_READ,
            self._read_request_payload(request),
            "read",
            timeout=timeout,
        )
        return self._read_result_from_json(response)

    def list_engines(
        self,
        overrides: Optional[dict[str, str]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> list[ParserEngineInfo]:
        return self._list_engines_at(self._base(), overrides, timeout=timeout)

    def _list_engines_at(
        self,
        base: str,
        overrides: Optional[dict[str, str]],
        *,
        timeout: Optional[float],
    ) -> list[ParserEngineInfo]:
        if not base:
            raise DocReaderHTTPError("docreader service not connected")
        response = self._post_json(
            self.PATH_LIST_ENGINES,
            {"config_overrides": dict(overrides)} if overrides else {},
            "list-engines",
            timeout=timeout,
            base_url=base,
        )
        engines = response.get("engines") or []
        if not isinstance(engines, list):
            raise DocReaderHTTPError(
                "http decode list-engines response: engines is not a list"
            )
        result = []
        for engine in engines:
            if not isinstance(engine, dict):
                raise DocReaderHTTPError(
                    "http decode list-engines response: engine is not an object"
                )
            file_types = engine.get("file_types", [])
            if not isinstance(file_types, list) or any(
                not isinstance(file_type, str) for file_type in file_types
            ):
                raise DocReaderHTTPError(
                    "http decode list-engines response: file_types is not a string list"
                )
            result.append(
                ParserEngineInfo(
                    name=str(engine.get("name", "")),
                    description=str(engine.get("description", "")),
                    file_types=list(file_types),
                    available=bool(engine.get("available", False)),
                    unavailable_reason=str(engine.get("unavailable_reason", "")),
                )
            )
        return result

    def preprocess_image(
        self, image: bytes, *, timeout: Optional[float] = None
    ) -> tuple[bytes, bool]:
        # The Go HTTP reader does not expose this capability. Its contract is
        # a normal fallback verdict so the caller OCRs the original bytes.
        return b"", True
