"""PaddleOCR-VL AI Studio asynchronous cloud reader."""

from __future__ import annotations

import json
import mimetypes
from pathlib import PurePosixPath
import time
from typing import Any, Mapping, Optional

import requests

from docreader.client.domain_reader import ImageRef, ReadRequest, ReadResult
from docreader.utils.ssrf import is_ssrf_safe_url

from .html_table_normalizer import normalize_html_tables
from .mineru_reader import (
    _ensure_original_image_ref,
    _env_timeout,
    _parse_bool,
    _read_response_limited,
)
from .mineru_result import mineru_image_original_refs
from .paddleocr_vl_layout import paddleocr_vl_source_blocks
from .paddleocr_vl_reader import (
    PaddleOCRVLReaderError,
    PaddleOCRVLTimeoutError,
    _new_paddle_session,
    _recognition_params,
    _validate_endpoint,
)


DEFAULT_PADDLEOCR_VL_CLOUD_BASE_URL = (
    "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
)
DEFAULT_PADDLEOCR_VL_CLOUD_MODEL = "PaddleOCR-VL-1.6"
DEFAULT_PADDLEOCR_VL_CLOUD_TIMEOUT = 600.0
PADDLEOCR_VL_CLOUD_POLL_INTERVAL = 5.0
MAX_JSON_RESPONSE_BYTES = 16 << 20
MAX_RESULT_RESPONSE_BYTES = 1 << 30
MAX_REMOTE_IMAGE_BYTES = 10 << 20
MAX_ERROR_PREVIEW_BYTES = 4 << 10


class PaddleOCRVLCloudReaderError(PaddleOCRVLReaderError):
    """Transport or protocol failure from PaddleOCR-VL Cloud."""


def _bounded_body(response: requests.Response, limit: int, label: str) -> bytes:
    # Read one byte past the cap so an oversized body cannot be mistaken for
    # a complete, valid response.
    body = _read_response_limited(response, limit + 1)
    if len(body) > limit:
        raise PaddleOCRVLCloudReaderError(f"{label} exceeds {limit} bytes")
    return body


def _json_object(body: bytes, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(body)
    except (TypeError, ValueError) as exc:
        raise PaddleOCRVLCloudReaderError(f"{label}: decode response: {exc}") from exc
    if not isinstance(value, Mapping):
        raise PaddleOCRVLCloudReaderError(f"{label}: response must be an object")
    return value


class PaddleOCRVLCloudReader:
    """Submit an OCR job, poll it, and fetch its JSONL result and images."""

    def __init__(
        self,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        session: Optional[requests.Session] = None,
        poll_interval: float = PADDLEOCR_VL_CLOUD_POLL_INTERVAL,
    ) -> None:
        values = dict(overrides or {})
        self.token = str(values.get("paddleocr_vl_cloud_token") or "").strip()
        self.base_url = str(
            values.get("paddleocr_vl_cloud_base_url")
            or DEFAULT_PADDLEOCR_VL_CLOUD_BASE_URL
        ).strip().rstrip("/")
        self.model = str(
            values.get("paddleocr_vl_cloud_model")
            or DEFAULT_PADDLEOCR_VL_CLOUD_MODEL
        )
        self.use_seal = _parse_bool(
            str(values.get("paddleocr_vl_cloud_use_seal_recognition") or ""), True
        )
        self.use_chart = _parse_bool(
            str(values.get("paddleocr_vl_cloud_use_chart_recognition") or ""), False
        )
        self.timeout = _env_timeout(
            "WEKNORA_PADDLEOCR_VL_CLOUD_TIMEOUT",
            DEFAULT_PADDLEOCR_VL_CLOUD_TIMEOUT,
        )
        self.poll_interval = max(0.0, float(poll_interval))
        self._session, self._owns_session = _new_paddle_session(session)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"bearer {self.token}"}

    def _submit(self, request: ReadRequest, timeout: float) -> str:
        file_name = request.file_name
        if not file_name:
            extension = (request.file_type or "").strip().lstrip(".") or "pdf"
            file_name = f"document.{extension}"
        file_name = PurePosixPath(file_name.replace("\\", "/")).name
        data = {
            "model": self.model,
            "optionalPayload": json.dumps(
                _recognition_params(self.use_seal, self.use_chart),
                ensure_ascii=False,
                separators=(",", ":"),
            ),
        }
        try:
            response = self._session.post(
                self.base_url,
                data=data,
                files={"file": (file_name, request.file_content)},
                headers=self._headers(),
                timeout=timeout,
                allow_redirects=True,
                stream=True,
            )
        except requests.Timeout as exc:
            raise PaddleOCRVLTimeoutError("PaddleOCR-VL Cloud submit timed out") from exc
        except requests.RequestException as exc:
            raise PaddleOCRVLCloudReaderError(f"submit: HTTP request: {exc}") from exc
        try:
            if response.status_code != 200:
                preview = _read_response_limited(response, MAX_ERROR_PREVIEW_BYTES)
                raise PaddleOCRVLCloudReaderError(
                    f"API status {response.status_code}: {preview.decode(errors='replace')}"
                )
            body = _bounded_body(response, MAX_JSON_RESPONSE_BYTES, "submit response")
            decoded = _json_object(body, "submit")
            data_value = decoded.get("data")
            job_id = data_value.get("jobId") if isinstance(data_value, Mapping) else None
            if not isinstance(job_id, str) or not job_id:
                raise PaddleOCRVLCloudReaderError(
                    f"API returned no jobId: {body.decode(errors='replace')}"
                )
            return job_id
        finally:
            response.close()

    def _poll(self, job_id: str, deadline: float) -> str:
        url = f"{self.base_url}/{requests.utils.quote(job_id, safe='')}"
        polls = 0
        while time.monotonic() < deadline:
            polls += 1
            try:
                response = self._session.get(
                    url,
                    headers=self._headers(),
                    timeout=min(30.0, max(0.1, deadline - time.monotonic())),
                    allow_redirects=True,
                    stream=True,
                )
                try:
                    if response.status_code != 200:
                        _read_response_limited(response, 4 << 10)
                        body = None
                    else:
                        body = _bounded_body(
                            response, MAX_JSON_RESPONSE_BYTES, "poll response"
                        )
                finally:
                    response.close()
                if body is not None:
                    decoded = _json_object(body, "poll")
                    data = decoded.get("data")
                    data = data if isinstance(data, Mapping) else {}
                    state = str(data.get("state") or "").lower()
                    if state == "done":
                        result_url = data.get("resultUrl")
                        json_url = result_url.get("jsonUrl") if isinstance(result_url, Mapping) else None
                        if not isinstance(json_url, str) or not json_url:
                            raise PaddleOCRVLCloudReaderError("state=done but no jsonUrl")
                        return json_url
                    if state == "failed":
                        raise PaddleOCRVLCloudReaderError(
                            f"task failed: {data.get('errorMsg', '')}"
                        )
            except (requests.RequestException, PaddleOCRVLCloudReaderError) as exc:
                # Go retries transient poll failures and malformed responses;
                # terminal task states above return/raise before this clause.
                if isinstance(exc, PaddleOCRVLCloudReaderError) and str(exc).startswith(
                    ("state=done", "task failed")
                ):
                    raise
            remaining = deadline - time.monotonic()
            if remaining > 0 and self.poll_interval:
                time.sleep(min(self.poll_interval, remaining))
        raise PaddleOCRVLTimeoutError(
            f"PaddleOCR-VL Cloud task timed out after {self.timeout:g}s ({polls} polls)"
        )

    def _fetch_results(
        self, jsonl_url: str
    ) -> tuple[str, dict[str, str], list[Mapping[str, Any]]]:
        _validate_endpoint(jsonl_url)
        try:
            response = self._session.get(
                jsonl_url, timeout=120.0, allow_redirects=True, stream=True
            )
        except requests.RequestException as exc:
            raise PaddleOCRVLCloudReaderError(f"download jsonl: {exc}") from exc
        try:
            if response.status_code != 200:
                raise PaddleOCRVLCloudReaderError(
                    f"download jsonl status {response.status_code}"
                )
            body = _bounded_body(response, MAX_RESULT_RESPONSE_BYTES, "jsonl body")
        finally:
            response.close()

        texts: list[str] = []
        images: dict[str, str] = {}
        pages: list[Mapping[str, Any]] = []
        for line in body.decode("utf-8", errors="replace").strip().splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except (TypeError, ValueError):
                continue  # Go deliberately skips malformed JSONL lines.
            result = item.get("result") if isinstance(item, Mapping) else None
            page_entries = result.get("layoutParsingResults") if isinstance(result, Mapping) else None
            if not isinstance(page_entries, list):
                continue
            for page in page_entries:
                if not isinstance(page, Mapping):
                    continue
                pages.append(page)
                markdown = page.get("markdown")
                if not isinstance(markdown, Mapping):
                    continue
                text = str(markdown.get("text") or "")
                if text.strip():
                    texts.append(text)
                page_images = markdown.get("images")
                if isinstance(page_images, Mapping):
                    for path, url in page_images.items():
                        if isinstance(url, str):
                            images.setdefault(str(path), url)
        return "\n\n".join(texts), images, pages

    def _download_images(self, markdown: str, image_urls: Mapping[str, str]) -> list[ImageRef]:
        refs: list[ImageRef] = []
        for path, url in image_urls.items():
            original_refs = mineru_image_original_refs(markdown, path)
            if not original_refs:
                continue
            safe, _ = is_ssrf_safe_url(url)
            if not safe:
                continue
            try:
                response = self._session.get(
                    url, timeout=60.0, allow_redirects=True, stream=True
                )
                try:
                    if response.status_code != 200:
                        continue
                    data = _bounded_body(response, MAX_REMOTE_IMAGE_BYTES, "image")
                finally:
                    response.close()
            except (requests.RequestException, PaddleOCRVLCloudReaderError):
                continue
            mime_type = mimetypes.guess_type(path)[0] or "image/png"
            refs.extend(
                ImageRef(
                    filename=path,
                    original_ref=original_ref,
                    mime_type=mime_type,
                    image_data=data,
                )
                for original_ref in original_refs
            )
        return refs

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        if not self.token:
            return ReadResult(error="PaddleOCR-VL Cloud token is not configured")
        try:
            _validate_endpoint(self.base_url)
        except PaddleOCRVLReaderError as exc:
            return ReadResult(error=str(exc).replace("PaddleOCR-VL endpoint", "PaddleOCR-VL Cloud base URL"))
        if not request.file_content:
            return ReadResult(error="no file content provided")
        effective_timeout = self.timeout
        if timeout is not None and timeout > 0:
            effective_timeout = min(effective_timeout, timeout)
        try:
            job_id = self._submit(request, effective_timeout)
            # Go gives submit and the complete poll lifecycle the configured
            # timeout independently; an RPC timeout can shorten either phase.
            poll_timeout = effective_timeout
            if timeout is not None and timeout > 0:
                poll_timeout = min(poll_timeout, timeout)
            jsonl_url = self._poll(job_id, time.monotonic() + poll_timeout)
            markdown, images, pages = self._fetch_results(jsonl_url)
        except (PaddleOCRVLReaderError, requests.RequestException) as exc:
            raise PaddleOCRVLCloudReaderError(str(exc)) from exc
        markdown = normalize_html_tables(markdown)
        refs = self._download_images(markdown, images)
        markdown, refs = _ensure_original_image_ref(request, markdown, refs)
        return ReadResult(
            markdown_content=markdown,
            image_refs=refs or None,
            source_blocks=paddleocr_vl_source_blocks(markdown, pages, request.file_type)
            or None,
        )


def ping_paddleocr_vl_cloud(token: str) -> tuple[bool, str]:
    if not (token or "").strip():
        return False, "未配置 PaddleOCR-VL Cloud Token"
    return True, ""


__all__ = [
    "DEFAULT_PADDLEOCR_VL_CLOUD_BASE_URL",
    "DEFAULT_PADDLEOCR_VL_CLOUD_MODEL",
    "DEFAULT_PADDLEOCR_VL_CLOUD_TIMEOUT",
    "PaddleOCRVLCloudReader",
    "PaddleOCRVLCloudReaderError",
    "ping_paddleocr_vl_cloud",
]
