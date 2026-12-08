"""MinerU Cloud batch API reader.

The cloud API is a separate transport from the self-hosted V1 reader:
apply signed upload URLs, upload bytes without the API key, poll a batch, then
consume inline markdown or the result zip.
"""

from __future__ import annotations

import json
from pathlib import PurePosixPath
import time
from typing import Any, Mapping, Optional
import uuid

import requests

from docreader.client.domain_reader import ReadRequest, ReadResult

from .mineru_layout import (
    extract_mineru_content_list_from_zip,
    mineru_source_blocks,
)
from .mineru_reader import (
    _ensure_original_image_ref,
    _env_timeout,
    MinerUReaderError,
    _new_session,
    _parse_bool,
    _read_response_limited,
    _validate_endpoint,
    extract_markdown_zip,
)


DEFAULT_MINERU_CLOUD_TIMEOUT = 600.0
DEFAULT_MINERU_CLOUD_BASE_URL = "https://mineru.net/api/v4"
MINERU_CLOUD_POLL_INTERVAL = 3.0
MINERU_CLOUD_API_TIMEOUT = 30.0
MINERU_CLOUD_UPLOAD_TIMEOUT = 120.0


class MinerUCloudReaderError(RuntimeError):
    """MinerU Cloud transport or API failure."""


def _cloud_error_message(body: bytes) -> str:
    try:
        value = json.loads(body)
    except (TypeError, ValueError):
        return ""
    if not isinstance(value, Mapping):
        return ""
    return str(value.get("msg") or value.get("message") or "")


def _cloud_extension(request: ReadRequest) -> str:
    name = request.file_name or ""
    extension = PurePosixPath(name.replace("\\", "/")).suffix
    if not extension and request.file_type:
        extension = "." + request.file_type
    return extension or ".pdf"


def _cloud_file_name(request: ReadRequest, extension: str) -> str:
    file_name = (request.file_name or "")
    if not file_name.endswith(extension):
        file_name = file_name + extension
    if file_name == extension:
        return "document" + extension
    return file_name


def _effective_timeout(configured: float, requested: Optional[float]) -> float:
    if requested is not None and requested > 0:
        return min(configured, requested)
    return configured


def _validate_cloud_endpoint(endpoint: str) -> None:
    """Apply the shared SSRF policy with the cloud reader's error boundary."""

    try:
        _validate_endpoint(endpoint)
    except MinerUReaderError as exc:
        raise MinerUCloudReaderError(str(exc)) from exc


class MinerUCloudReader:
    """Read documents through MinerU Cloud's v4 batch API."""

    def __init__(
        self,
        overrides: Optional[Mapping[str, str]] = None,
        *,
        session: Optional[requests.Session] = None,
    ) -> None:
        values = dict(overrides or {})
        self.api_key = str(values.get("mineru_api_key", "")).strip()
        self.base_url = DEFAULT_MINERU_CLOUD_BASE_URL.rstrip("/")
        self.timeout = _env_timeout(
            "WEKNORA_MINERU_CLOUD_TIMEOUT", DEFAULT_MINERU_CLOUD_TIMEOUT
        )
        self.poll_interval = MINERU_CLOUD_POLL_INTERVAL
        self.model = str(values.get("mineru_cloud_model", "")).strip() or "pipeline"
        self.formula_enable = _parse_bool(
            values.get("mineru_cloud_enable_formula", ""), True
        )
        self.table_enable = _parse_bool(
            values.get("mineru_cloud_enable_table", ""), True
        )
        self.ocr_enable = _parse_bool(
            values.get("mineru_cloud_enable_ocr", ""), True
        )
        self.language = str(values.get("mineru_cloud_language", "")).strip() or "ch"
        self._session, self._owns_session = _new_session(session)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def _url(self, path: str) -> str:
        return self.base_url.rstrip("/") + "/" + path.lstrip("/")

    def _request_timeout(self, deadline: float, cap: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("MinerU Cloud request timed out")
        return min(cap, remaining)

    def _auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        if not self.api_key:
            return ReadResult(error="MinerU Cloud API key is not configured")
        if not request.file_content:
            return ReadResult(error="no file content provided")

        configured_timeout = _effective_timeout(self.timeout, timeout)
        deadline = time.monotonic() + configured_timeout
        extension = _cloud_extension(request)
        file_name = _cloud_file_name(request, extension)
        try:
            batch_id, upload_url = self._apply_upload_urls(
                file_name, extension, deadline
            )
            self._upload_file(upload_url, request.file_content, deadline)
            markdown, image_refs, content_list = self._poll_batch_result(
                batch_id, deadline
            )
        except TimeoutError as exc:
            raise MinerUCloudReaderError(str(exc)) from exc
        except MinerUCloudReaderError:
            raise
        markdown, image_refs = _ensure_original_image_ref(
            request, markdown, image_refs
        )
        return ReadResult(
            markdown_content=markdown,
            image_refs=image_refs or None,
            source_blocks=mineru_source_blocks(
                markdown, content_list, request.file_type
            )
            or None,
        )

    def _apply_upload_urls(
        self, file_name: str, extension: str, deadline: float
    ) -> tuple[str, str]:
        model_version = "MinerU-HTML" if extension.lower() == ".html" else self.model
        payload = {
            "files": [{"name": file_name, "data_id": str(uuid.uuid4())}],
            "model_version": model_version,
            "is_ocr": self.ocr_enable,
            "enable_formula": self.formula_enable,
            "enable_table": self.table_enable,
            "language": self.language,
        }
        url = self._url("/file-urls/batch")
        _validate_cloud_endpoint(url)
        try:
            response = self._session.post(
                url,
                json=payload,
                headers={**self._auth_headers(), "Content-Type": "application/json"},
                timeout=self._request_timeout(deadline, MINERU_CLOUD_API_TIMEOUT),
                stream=True,
            )
        except requests.Timeout as exc:
            raise TimeoutError("MinerU Cloud apply upload URLs timed out") from exc
        except requests.RequestException as exc:
            raise MinerUCloudReaderError(f"apply upload URLs: {exc}") from exc
        try:
            body = _read_response_limited(response, 16 << 20)
            if response.status_code != 200:
                raise MinerUCloudReaderError(
                    f"API status {response.status_code}: "
                    f"{_cloud_error_message(body) or body.decode(errors='replace')}"
                )
            try:
                result = json.loads(body)
            except (TypeError, ValueError) as exc:
                raise MinerUCloudReaderError(f"decode response: {exc}") from exc
            if not isinstance(result, Mapping):
                raise MinerUCloudReaderError("decode response: expected object")
            if result.get("code") not in (0, None):
                raise MinerUCloudReaderError(f"API error: {result.get('msg', '')}")
            data = result.get("data")
            file_urls = data.get("file_urls") if isinstance(data, Mapping) else None
            if not isinstance(file_urls, list) or not file_urls:
                raise MinerUCloudReaderError("API returned no file_urls")
            batch_id = str(data.get("batch_id", "")) if isinstance(data, Mapping) else ""
            if not batch_id:
                raise MinerUCloudReaderError("API returned no batch_id")
            return batch_id, str(file_urls[0])
        finally:
            response.close()

    def _upload_file(self, upload_url: str, content: bytes, deadline: float) -> None:
        _validate_cloud_endpoint(upload_url)
        try:
            response = self._session.put(
                upload_url,
                data=content,
                timeout=self._request_timeout(deadline, MINERU_CLOUD_UPLOAD_TIMEOUT),
                stream=True,
            )
        except requests.Timeout as exc:
            raise TimeoutError("MinerU Cloud file upload timed out") from exc
        except requests.RequestException as exc:
            raise MinerUCloudReaderError(f"PUT upload: {exc}") from exc
        try:
            if response.status_code >= 300:
                raise MinerUCloudReaderError(
                    f"PUT upload status {response.status_code}"
                )
        finally:
            response.close()

    def _poll_batch_result(
        self, batch_id: str, deadline: float
    ) -> tuple[str, list, Optional[bytes]]:
        poll_count = 0
        while time.monotonic() < deadline:
            poll_count += 1
            try:
                items = self._fetch_batch_status(batch_id, deadline)
            except TimeoutError:
                raise
            except MinerUCloudReaderError:
                items = None
            if not items:
                self._sleep_until(deadline)
                continue
            item = items[0]
            state = str(item.get("state", "")).lower()
            if state == "failed":
                raise MinerUCloudReaderError(
                    f"MinerU Cloud task failed: {item.get('err_msg', '')}"
                )
            if state == "done":
                return self._extract_done_result(item, deadline)
            self._sleep_until(deadline)
        raise MinerUCloudReaderError(
            f"MinerU Cloud task timed out after {self.timeout:g}s ({poll_count} polls)"
        )

    def _sleep_until(self, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(self.poll_interval, remaining))

    def _fetch_batch_status(self, batch_id: str, deadline: float) -> Optional[list[dict[str, Any]]]:
        url = self._url(f"/extract-results/batch/{requests.utils.quote(batch_id, safe='')}")
        _validate_cloud_endpoint(url)
        remaining = deadline - time.monotonic()
        request_timeout = self._request_timeout(deadline, MINERU_CLOUD_API_TIMEOUT)
        try:
            response = self._session.get(
                url,
                headers=self._auth_headers(),
                timeout=request_timeout,
                stream=True,
            )
        except requests.Timeout as exc:
            if remaining <= MINERU_CLOUD_API_TIMEOUT:
                raise TimeoutError("MinerU Cloud poll timed out") from exc
            raise MinerUCloudReaderError("poll request timed out") from exc
        except requests.RequestException as exc:
            raise MinerUCloudReaderError(f"poll request: {exc}") from exc
        try:
            body = _read_response_limited(response, 16 << 20)
            try:
                result = json.loads(body)
            except (TypeError, ValueError) as exc:
                raise MinerUCloudReaderError(f"decode poll response: {exc}") from exc
            if not isinstance(result, Mapping):
                raise MinerUCloudReaderError("decode poll response: expected object")
            if result.get("code") not in (0, None):
                raise MinerUCloudReaderError(
                    f"poll error code={result.get('code')} msg={result.get('msg', '')}"
                )
            data = result.get("data")
            raw = data.get("extract_result") if isinstance(data, Mapping) else None
            if raw in (None, "", [], {}):
                return None
            if isinstance(raw, list):
                return [item for item in raw if isinstance(item, Mapping)]
            if isinstance(raw, Mapping):
                return [dict(raw)]
            if isinstance(raw, str):
                try:
                    decoded = json.loads(raw)
                except (TypeError, ValueError) as exc:
                    raise MinerUCloudReaderError(
                        f"decode extract_result: {exc}"
                    ) from exc
                if isinstance(decoded, list):
                    return [item for item in decoded if isinstance(item, Mapping)]
                if isinstance(decoded, Mapping):
                    return [dict(decoded)]
            raise MinerUCloudReaderError("decode extract_result: expected object or array")
        finally:
            response.close()

    def _extract_done_result(
        self, item: Mapping[str, Any], deadline: float
    ) -> tuple[str, list, Optional[bytes]]:
        markdown = str(item.get("markdown") or item.get("content") or item.get("text") or "")
        if markdown:
            return markdown, [], None
        zip_url = str(item.get("full_zip_url") or "")
        if not zip_url:
            raise MinerUCloudReaderError(
                "MinerU Cloud state=done but no markdown/content or full_zip_url"
            )
        _validate_cloud_endpoint(zip_url)
        try:
            response = self._session.get(
                zip_url,
                timeout=self._request_timeout(deadline, MINERU_CLOUD_UPLOAD_TIMEOUT),
                stream=True,
            )
        except requests.Timeout as exc:
            raise TimeoutError("MinerU Cloud zip download timed out") from exc
        except requests.RequestException as exc:
            raise MinerUCloudReaderError(f"download zip: {exc}") from exc
        try:
            if response.status_code != 200:
                raise MinerUCloudReaderError(
                    f"download zip status {response.status_code}"
                )
            chunks = [bytes(chunk) for chunk in response.iter_content(64 << 10) if chunk]
            zip_data = b"".join(chunks)
        finally:
            response.close()
        try:
            markdown, image_refs = extract_markdown_zip(zip_data)
        except Exception as exc:
            if isinstance(exc, MinerUCloudReaderError):
                raise
            raise MinerUCloudReaderError(f"extract zip: {exc}") from exc
        return markdown, image_refs, extract_mineru_content_list_from_zip(zip_data)


def ping_mineru_cloud(
    api_key: str,
    *,
    base_url: str = DEFAULT_MINERU_CLOUD_BASE_URL,
    session: Optional[requests.Session] = None,
) -> tuple[bool, str]:
    """Check cloud API reachability and distinguish invalid credentials."""

    api_key = (api_key or "").strip()
    if not api_key:
        return False, "未配置 MinerU Cloud API Key"
    endpoint = base_url.rstrip("/") + "/file-urls/batch"
    try:
        _validate_cloud_endpoint(endpoint)
        owned_session, owns = _new_session(session)
        try:
            response = owned_session.post(
                endpoint,
                json={"files": [], "model_version": "pipeline"},
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                timeout=10.0,
                stream=True,
            )
            try:
                if response.status_code in {401, 403}:
                    return False, "MinerU Cloud API Key 无效"
                return True, ""
            finally:
                response.close()
        finally:
            if owns:
                owned_session.close()
    except (
        MinerUCloudReaderError,
        MinerUReaderError,
        requests.RequestException,
        TimeoutError,
    ) as exc:
        return False, f"MinerU Cloud 不可达: {exc}"


__all__ = [
    "DEFAULT_MINERU_CLOUD_BASE_URL",
    "DEFAULT_MINERU_CLOUD_TIMEOUT",
    "MINERU_CLOUD_POLL_INTERVAL",
    "MinerUCloudReader",
    "MinerUCloudReaderError",
    "ping_mineru_cloud",
]
