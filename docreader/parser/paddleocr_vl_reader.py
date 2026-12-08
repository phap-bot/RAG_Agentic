"""Self-hosted PaddleOCR-VL HTTP reader."""

from __future__ import annotations

import base64
import json
import os
from typing import Any, Mapping, Optional

import requests

from docreader.client.domain_reader import ReadRequest, ReadResult
from docreader.client.http_reader import _PinnedHTTPAdapter
from docreader.utils.ssrf import is_ssrf_safe_url

from .html_table_normalizer import normalize_html_tables
from .mineru_reader import (
    _ensure_original_image_ref,
    _env_timeout,
    _parse_bool,
)
from .mineru_result import process_mineru_images
from .paddleocr_vl_layout import paddleocr_vl_source_blocks


DEFAULT_PADDLEOCR_VL_TIMEOUT = 1000.0
PADDLEOCR_VL_API_TIMEOUT = 5.0


class PaddleOCRVLReaderError(RuntimeError):
    """Transport or PaddleOCR-VL protocol failure."""


class PaddleOCRVLTimeoutError(PaddleOCRVLReaderError, TimeoutError):
    """A PaddleOCR-VL request exceeded its configured deadline."""


def _new_paddle_session(
    session: Optional[requests.Session],
) -> tuple[requests.Session, bool]:
    if session is not None:
        return session, False
    owned = requests.Session()
    owned.trust_env = False
    owned.max_redirects = 5
    adapter = _PinnedHTTPAdapter(max_retries=0)
    owned.mount("http://", adapter)
    owned.mount("https://", adapter)
    return owned, True


def _validate_endpoint(endpoint: str) -> None:
    safe, reason = is_ssrf_safe_url(endpoint)
    if not safe:
        raise PaddleOCRVLReaderError(
            f"PaddleOCR-VL endpoint blocked by SSRF policy: {reason}"
        )


def _file_type_code(request: ReadRequest) -> int:
    file_type = (request.file_type or "").strip().lower().lstrip(".")
    if not file_type and request.file_name:
        file_type = os.path.splitext(request.file_name)[1].lower().lstrip(".")
    return 0 if file_type == "pdf" else 1


def _recognition_params(use_seal: bool, use_chart: bool) -> dict[str, Any]:
    return {
        "markdownIgnoreLabels": [
            "header",
            "header_image",
            "footer",
            "footer_image",
            "number",
            "footnote",
            "aside_text",
        ],
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useLayoutDetection": True,
        "useChartRecognition": use_chart,
        "useSealRecognition": use_seal,
        "useOcrForImageBlock": False,
        "mergeTables": True,
        "relevelTitles": True,
        "restructurePages": True,
        "layoutShapeMode": "auto",
        "promptLabel": "ocr",
        "layoutNms": True,
        "repetitionPenalty": 1,
        "temperature": 0,
        "topP": 1,
        "minPixels": 147384,
        "maxPixels": 2822400,
    }


class PaddleOCRVLReader:
    """Read documents through PaddleX's synchronous ``/layout-parsing`` API."""

    def __init__(
        self,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        session: Optional[requests.Session] = None,
    ) -> None:
        values = dict(overrides or {})
        self.endpoint = str(values.get("paddleocr_vl_endpoint") or "").strip().rstrip("/")
        self.timeout = _env_timeout(
            "WEKNORA_PADDLEOCR_VL_TIMEOUT", DEFAULT_PADDLEOCR_VL_TIMEOUT
        )
        self.use_seal = _parse_bool(
            str(values.get("paddleocr_vl_use_seal_recognition") or ""), True
        )
        self.use_chart = _parse_bool(
            str(values.get("paddleocr_vl_use_chart_recognition") or ""), False
        )
        self._session, self._owns_session = _new_paddle_session(session)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def _payload(self, request: ReadRequest) -> dict[str, Any]:
        payload = _recognition_params(self.use_seal, self.use_chart)
        payload.update(
            {
                "file": base64.b64encode(request.file_content).decode("ascii"),
                "fileType": _file_type_code(request),
                "visualize": False,
            }
        )
        return payload

    def _pages(self, response: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        result = response.get("result")
        if not isinstance(result, Mapping) or "layoutParsingResults" not in result:
            return []
        pages = result["layoutParsingResults"]
        if not isinstance(pages, list):
            raise PaddleOCRVLReaderError(
                "PaddleOCR-VL layoutParsingResults must be an array"
            )
        if any(not isinstance(page, Mapping) for page in pages):
            raise PaddleOCRVLReaderError(
                "PaddleOCR-VL layoutParsingResults contains an invalid page"
            )
        return list(pages)

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        if not self.endpoint:
            return ReadResult(error="PaddleOCR-VL endpoint is not configured")
        try:
            _validate_endpoint(self.endpoint)
        except PaddleOCRVLReaderError as exc:
            return ReadResult(error=str(exc))
        if not request.file_content:
            return ReadResult(error="no file content provided")

        effective_timeout = self.timeout
        if timeout is not None and timeout > 0:
            effective_timeout = min(effective_timeout, timeout)
        try:
            response = self._session.post(
                self.endpoint + "/layout-parsing",
                json=self._payload(request),
                headers={"Content-Type": "application/json"},
                timeout=effective_timeout,
                allow_redirects=True,
                stream=True,
            )
        except requests.Timeout as exc:
            raise PaddleOCRVLTimeoutError("PaddleOCR-VL layout-parsing timed out") from exc
        except requests.RequestException as exc:
            raise PaddleOCRVLReaderError(
                f"PaddleOCR-VL layout-parsing: HTTP request: {exc}"
            ) from exc

        try:
            try:
                body = response.content
            except requests.RequestException as exc:
                raise PaddleOCRVLReaderError(
                    f"PaddleOCR-VL read response body: {exc}"
                ) from exc
            if response.status_code != 200:
                raise PaddleOCRVLReaderError(
                    f"PaddleOCR-VL API status {response.status_code}: "
                    f"{body.decode(errors='replace')}"
                )
            try:
                decoded = json.loads(body)
            except (TypeError, ValueError) as exc:
                raise PaddleOCRVLReaderError(
                    f"PaddleOCR-VL decode response: {exc}"
                ) from exc
            if not isinstance(decoded, Mapping):
                raise PaddleOCRVLReaderError("PaddleOCR-VL response must be an object")
            error_code = decoded.get("errorCode", 0)
            if isinstance(error_code, bool) or not isinstance(error_code, int):
                raise PaddleOCRVLReaderError("PaddleOCR-VL errorCode is invalid")
            if error_code != 0:
                raise PaddleOCRVLReaderError(
                    f"PaddleOCR-VL error {error_code}: {decoded.get('errorMsg', '')}"
                )
            pages = self._pages(decoded)
        finally:
            response.close()

        texts: list[str] = []
        images: dict[str, str] = {}
        for page in pages:
            markdown = page.get("markdown")
            if not isinstance(markdown, Mapping):
                continue
            text = str(markdown.get("text") or "")
            if text.strip():
                texts.append(text)
            page_images = markdown.get("images")
            if isinstance(page_images, Mapping):
                for path, encoded in page_images.items():
                    if path not in images and isinstance(encoded, str):
                        images[str(path)] = encoded
        markdown = "\n\n".join(texts)
        markdown = normalize_html_tables(markdown)
        image_refs, markdown = process_mineru_images(markdown, images)
        markdown, image_refs = _ensure_original_image_ref(request, markdown, image_refs)
        return ReadResult(
            markdown_content=markdown,
            image_refs=image_refs or None,
            source_blocks=paddleocr_vl_source_blocks(
                markdown, pages, request.file_type
            )
            or None,
        )


def ping_paddleocr_vl(
    endpoint: str, *, session: Optional[requests.Session] = None
) -> tuple[bool, str]:
    endpoint = (endpoint or "").strip().rstrip("/")
    if not endpoint:
        return False, "未配置 PaddleOCR-VL 端点"
    try:
        _validate_endpoint(endpoint)
    except PaddleOCRVLReaderError as exc:
        return False, f"PaddleOCR-VL 端点未通过 SSRF 校验: {exc.split(': ', 1)[-1]}"
    owned_session, owns = _new_paddle_session(session)
    try:
        response = owned_session.get(
            endpoint + "/layout-parsing", timeout=PADDLEOCR_VL_API_TIMEOUT
        )
        try:
            if response.status_code >= 500:
                return False, f"PaddleOCR-VL 服务返回状态 {response.status_code}"
            return True, ""
        finally:
            response.close()
    except requests.RequestException as exc:
        return False, f"PaddleOCR-VL 服务不可达: {exc}"
    finally:
        if owns:
            owned_session.close()


__all__ = [
    "DEFAULT_PADDLEOCR_VL_TIMEOUT",
    "PADDLEOCR_VL_API_TIMEOUT",
    "PaddleOCRVLReader",
    "PaddleOCRVLReaderError",
    "PaddleOCRVLTimeoutError",
    "ping_paddleocr_vl",
]
