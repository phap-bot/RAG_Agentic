"""Signed asynchronous WeKnoraCloud document-reader adapter."""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import string
import time
import uuid
from typing import Any, Optional
from urllib.parse import quote

import requests

from .domain_reader import (
    ParserEngineInfo,
    ReadRequest,
    ReadResult,
)
from .http_reader import (
    DocReaderHTTPError,
    HTTPDocumentReader,
    _PinnedHTTPAdapter,
)


WEKNORA_CLOUD_READER_BASE_URL = "https://weknora.weixin.qq.com/api/v1/doc"
_DEFAULT_HTTP_TIMEOUT = 500 * 60
_DEFAULT_POLL_TIMEOUT = 20 * 60
_INITIAL_POLL_INTERVAL = 0.5
_MAX_POLL_INTERVAL = 10.0
_NONCE_CHARS = string.ascii_letters + string.digits


def _md5_hex(value: str) -> str:
    return hashlib.md5(value.encode("utf-8")).hexdigest()


def _sign_headers(app_id: str, api_key: str, request_id: str, body: str) -> dict[str, str]:
    """Create the WeKnoraCloud headers using the Go signer contract."""

    timestamp = str(int(time.time()))
    nonce = "".join(secrets.choice(_NONCE_CHARS) for _ in range(16))
    body_md5 = _md5_hex(body or "{}")
    params = {
        "x-appid": app_id,
        "x-api-key": api_key,
        "x-request-id": request_id,
        "x-timestamp": timestamp,
        "x-nonce": nonce,
        "body": body_md5,
    }
    canonical = "&".join(
        f"{key}={quote(params[key], safe='-_.~')}" for key in sorted(params)
    )
    return {
        "X-APPID": app_id,
        "X-API-Key": api_key,
        "X-Request-ID": request_id,
        "X-Timestamp": timestamp,
        "X-Nonce": nonce,
        "X-Signature": _md5_hex(canonical),
    }


class WeKnoraCloudSignedDocumentReader:
    """DocumentReader implementation for the async signed cloud API."""

    ENGINE_NAME = "weknoracloud"
    ENGINE_DESCRIPTION = "WeKnoraCloud signed docreader"
    ENGINE_FILE_TYPES = [
        "docx",
        "doc",
        "pdf",
        "md",
        "markdown",
        "xlsx",
        "xls",
        "pptx",
        "ppt",
    ]

    def __init__(
        self,
        app_id: str,
        api_key: str,
        *,
        session: Optional[requests.Session] = None,
        poll_timeout: float = _DEFAULT_POLL_TIMEOUT,
        initial_poll_interval: float = _INITIAL_POLL_INTERVAL,
        max_poll_interval: float = _MAX_POLL_INTERVAL,
    ) -> None:
        if not app_id:
            raise ValueError("WeKnoraCloud appID is required")
        if not api_key:
            raise ValueError("WeKnoraCloud apiKey is required")
        self.app_id = app_id
        self.api_key = api_key
        self._owns_session = session is None
        self._session = session if session is not None else requests.Session()
        if self._owns_session:
            self._session.trust_env = False
            adapter = _PinnedHTTPAdapter(max_retries=0)
            self._session.mount("http://", adapter)
            self._session.mount("https://", adapter)
        self._poll_timeout = poll_timeout
        self._initial_poll_interval = initial_poll_interval
        self._max_poll_interval = max_poll_interval

    def reconnect(self, addr: str) -> None:
        # The Go reader targets a fixed cloud endpoint; addr is intentionally
        # ignored for lifecycle compatibility.
        return None

    def is_connected(self) -> bool:
        return True

    def close(self) -> None:
        # Keep the Go lifecycle: closing does not disable this fixed cloud
        # reader. A caller-owned injected session is never closed here.
        if self._owns_session:
            self._session.close()

    def list_engines(
        self,
        overrides: Optional[dict[str, str]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> list[ParserEngineInfo]:
        del overrides, timeout
        return [
            ParserEngineInfo(
                name=self.ENGINE_NAME,
                description=self.ENGINE_DESCRIPTION,
                file_types=list(self.ENGINE_FILE_TYPES),
                available=True,
            )
        ]

    def preprocess_image(
        self, image: bytes, *, timeout: Optional[float] = None
    ) -> tuple[bytes, bool]:
        # Image straightening is available only from the local DocReader RPC.
        return b"", True

    @staticmethod
    def _request_payload(request: ReadRequest) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if request.parser_engine:
            config["parser_engine"] = request.parser_engine
        if request.parser_engine_overrides:
            config["parser_engine_overrides"] = {
                key: request.parser_engine_overrides[key]
                for key in sorted(request.parser_engine_overrides)
            }

        payload: dict[str, Any] = {}
        if request.file_content:
            payload["file_content"] = base64.b64encode(request.file_content).decode("ascii")
        for field in ("file_name", "file_type", "url", "title"):
            value = getattr(request, field)
            if value:
                payload[field] = value
        payload["config"] = config
        if request.request_id:
            payload["request_id"] = request.request_id
        return payload

    def _signed_request(self, body: bytes | None) -> tuple[dict[str, str], str]:
        body_text = (body or b"{}").decode("utf-8")
        request_id = str(uuid.uuid4())
        headers = _sign_headers(self.app_id, self.api_key, request_id, body_text)
        headers["Content-Type"] = "application/json"
        return headers, body_text

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        if request is None:
            raise TypeError("request must not be None")

        body_text = json.dumps(
            self._request_payload(request), ensure_ascii=True, separators=(",", ":")
        )
        # encoding/json escapes these HTML-sensitive characters by default.
        body_text = (
            body_text.replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )
        body = body_text.encode("utf-8")
        headers, _ = self._signed_request(body)
        request_timeout = _DEFAULT_HTTP_TIMEOUT if timeout is None else timeout
        try:
            response = self._session.post(
                f"{WEKNORA_CLOUD_READER_BASE_URL}/reader",
                data=body,
                headers=headers,
                timeout=request_timeout,
            )
        except requests.RequestException as exc:
            raise DocReaderHTTPError(f"http read failed: {exc}") from exc

        if response.status_code not in (200, 202):
            raise DocReaderHTTPError(
                f"http read status {response.status_code}: {response.text}"
            )
        try:
            submit = response.json()
        except (ValueError, requests.RequestException) as exc:
            raise DocReaderHTTPError(f"http decode read submit response: {exc}") from exc
        if not isinstance(submit, dict):
            raise DocReaderHTTPError("http decode read submit response: expected object")
        task_id = str(submit.get("task_id", "")).strip()
        if not task_id:
            raise DocReaderHTTPError("weknoracloud docreader submit response missing task_id")
        return self._poll_task(task_id, timeout=timeout)

    def _poll_task(self, task_id: str, *, timeout: Optional[float]) -> ReadResult:
        deadline = time.monotonic() + (
            self._poll_timeout if timeout is None else timeout
        )
        interval = self._initial_poll_interval
        status_url = f"{WEKNORA_CLOUD_READER_BASE_URL}/{task_id}"

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("weknoracloud docreader poll timed out")
            headers, _ = self._signed_request(None)
            try:
                response = self._session.get(
                    status_url,
                    data=b"{}",
                    headers=headers,
                    timeout=min(
                        _DEFAULT_HTTP_TIMEOUT if timeout is None else timeout,
                        remaining,
                    ),
                )
            except requests.RequestException as exc:
                raise DocReaderHTTPError(f"http poll task failed: {exc}") from exc

            if response.status_code != 200:
                raise DocReaderHTTPError(
                    f"http poll task status {response.status_code}: {response.text}"
                )
            try:
                task = response.json()
            except (ValueError, requests.RequestException) as exc:
                raise DocReaderHTTPError(f"http decode task response: {exc}") from exc
            if not isinstance(task, dict):
                raise DocReaderHTTPError("http decode task response: expected object")

            status = task.get("status")
            if status == "completed":
                result = task.get("result")
                if result is None:
                    return ReadResult()
                if not isinstance(result, dict):
                    raise DocReaderHTTPError("http decode task result: expected object")
                return HTTPDocumentReader._read_result_from_json(result)
            if status == "failed":
                raise DocReaderHTTPError(
                    "weknoracloud docreader task failed: "
                    + str(task.get("error") or task.get("message") or "")
                )
            if status == "cancelled":
                error = str(task.get("error") or "").strip()
                message = "weknoracloud docreader task cancelled"
                raise DocReaderHTTPError(f"{message}: {error}" if error else message)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("weknoracloud docreader poll timed out")
            time.sleep(min(interval, remaining))
            interval = min(interval * 1.5, self._max_poll_interval)


__all__ = [
    "WEKNORA_CLOUD_READER_BASE_URL",
    "WeKnoraCloudSignedDocumentReader",
    "_sign_headers",
]
