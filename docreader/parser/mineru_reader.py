"""Self-hosted MinerU HTTP reader.

This module owns the network boundary. Pure response/image helpers live in
:mod:`docreader.parser.mineru_result`; layout alignment lives in
:mod:`docreader.parser.mineru_layout`.
"""

from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import os
from pathlib import PurePosixPath
import re
import time
from typing import Any, Mapping, Optional
from urllib.parse import urljoin, urlsplit
import zipfile

import requests

from docreader.client.domain_reader import ImageRef, ReadRequest, ReadResult
from docreader.client.http_reader import _PinnedHTTPAdapter
from docreader.utils.ssrf import is_ssrf_safe_url

from .mineru_result import (
    mineru_upload_file_name,
    normalize_mineru_markdown,
    parse_mineru_file_parse_response,
    process_mineru_images,
    resolve_mineru_parse_method,
)
from .mineru_layout import (
    extract_mineru_content_list_from_response,
    extract_mineru_content_list_from_zip,
    mineru_source_blocks,
)


class MinerUReaderError(RuntimeError):
    """Transport, protocol, or MinerU API failure."""


class MinerUTimeoutError(MinerUReaderError, TimeoutError):
    """A MinerU operation exceeded its configured deadline."""


MINERU_PROTOCOL_LEGACY = "legacy"
MINERU_PROTOCOL_V1 = "v1"
DEFAULT_MINERU_TIMEOUT = 1000.0
MINERU_V1_API_TIMEOUT = 30.0
MINERU_V1_MAX_ZIP_BYTES = 1 << 30
MINERU_V1_CANCEL_BUDGET = 10.0
MINERU_V1_TIERS = frozenset({"flash", "basic", "standard", "advanced"})
_IMAGE_FORMATS = frozenset({"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"})


def _duration_seconds(raw: str, fallback: float) -> float:
    value = (raw or "").strip().lower()
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)(ns|us|µs|ms|s|m|h)", value)
    if not match:
        return fallback
    amount = float(match.group(1))
    unit = match.group(2)
    scale = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
    seconds = amount * scale
    return seconds if seconds > 0 else fallback


def _env_timeout(name: str, fallback: float) -> float:
    return _duration_seconds(os.environ.get(name, ""), fallback)


def _parse_bool(value: str, fallback: bool) -> bool:
    value = (value or "").strip().lower()
    if not value:
        return fallback
    return value in {"true", "1", "yes"}


def _string_or(value: str, fallback: str) -> str:
    value = (value or "").strip()
    return value or fallback


def resolve_mineru_tier(raw: str) -> str:
    value = (raw or "").strip().lower()
    return value if value in MINERU_V1_TIERS else ""


def _truncate(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit] + "..."


def _error_message(body: bytes | str) -> str:
    try:
        decoded = json.loads(body)
    except (TypeError, ValueError):
        return ""
    if not isinstance(decoded, Mapping):
        return ""
    error = decoded.get("error")
    if not isinstance(error, Mapping):
        return ""
    code = str(error.get("code", "") or "")
    message = str(error.get("message", "") or "")
    if code and message:
        return f"{code}: {message}"
    return message or code


def _read_response_limited(response: requests.Response, limit: int) -> bytes:
    """Read at most ``limit`` bytes, keeping large API errors in check."""

    iterator = getattr(response, "iter_content", None)
    if not callable(iterator):
        return response.content[:limit]
    chunks: list[bytes] = []
    total = 0
    for chunk in iterator(chunk_size=min(64 << 10, max(1, limit))):
        if not chunk:
            continue
        remaining = limit - total
        if remaining <= 0:
            break
        piece = bytes(chunk[:remaining])
        chunks.append(piece)
        total += len(piece)
        if total >= limit:
            break
    return b"".join(chunks)


def _new_session(session: Optional[requests.Session]) -> tuple[requests.Session, bool]:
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
        raise MinerUReaderError(f"MinerU URL blocked by SSRF check: {reason}")


def detect_mineru_protocol(
    session: requests.Session, endpoint: str, *, timeout: float = MINERU_V1_API_TIMEOUT
) -> str:
    """Probe ``/v1/health`` and distinguish MinerU 4.x from legacy servers."""

    _validate_endpoint(endpoint)
    url = endpoint.rstrip("/") + "/v1/health"
    try:
        response = session.get(url, timeout=timeout, allow_redirects=True, stream=True)
    except requests.RequestException as exc:
        raise MinerUReaderError(f"MinerU service unreachable: {exc}") from exc
    try:
        body = _read_response_limited(response, 64 << 10)
    finally:
        response.close()

    if response.status_code == 200:
        try:
            health = json.loads(body)
        except (TypeError, ValueError) as exc:
            raise MinerUReaderError(
                f"unexpected /v1/health response: {_truncate(body.decode(errors='replace'), 300)}"
            ) from exc
        if not isinstance(health, Mapping) or health.get("status") != "ok":
            raise MinerUReaderError(
                f"unexpected /v1/health response: {_truncate(body.decode(errors='replace'), 300)}"
            )
        return MINERU_PROTOCOL_V1
    if response.status_code in {404, 405}:
        return MINERU_PROTOCOL_LEGACY

    message = _error_message(body)
    if message:
        raise MinerUReaderError(
            f"MinerU service not ready (status {response.status_code}): {message}"
        )
    raise MinerUReaderError(
        f"MinerU /v1/health status {response.status_code}: "
        f"{_truncate(body.decode(errors='replace'), 300)}"
    )


def _mime_type(file_name: str) -> str:
    explicit = {
        ".pdf": "application/pdf",
        ".doc": "application/msword",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".ppt": "application/vnd.ms-powerpoint",
        ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".xls": "application/vnd.ms-excel",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".html": "text/html",
        ".htm": "text/html",
    }
    extension = PurePosixPath(file_name).suffix.lower()
    return explicit.get(extension) or mimetypes.guess_type(file_name)[0] or "application/octet-stream"


def _detect_content_type(data: bytes) -> str:
    """Small equivalent of Go's ``http.DetectContentType`` for image refs."""

    sample = data[:512]
    if sample.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if sample.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if sample.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if sample.startswith(b"BM"):
        return "image/bmp"
    if sample.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"WEBP":
        return "image/webp"
    if not sample:
        return "application/octet-stream"
    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        return "application/octet-stream"
    if all(char in "\t\n\r\f" or ord(char) >= 0x20 for char in text):
        return "text/plain; charset=utf-8"
    return "application/octet-stream"


def _ensure_original_image_ref(
    request: ReadRequest, markdown: str, image_refs: list[ImageRef]
) -> tuple[str, list[ImageRef]]:
    """Preserve the original bytes when MinerU OCRs a standalone image."""

    file_type = (request.file_type or "").strip().lower().lstrip(".")
    if not file_type:
        file_type = PurePosixPath(request.file_name or "").suffix.lower().lstrip(".")
    if file_type not in _IMAGE_FORMATS or not request.file_content:
        return markdown, image_refs
    file_name = request.file_name or f"image.{file_type}"
    ref_path = f"images/{file_name}"
    if ref_path in markdown:
        return markdown, image_refs
    image_line = f"![{file_name}]({ref_path})"
    markdown = image_line if not markdown.strip() else f"{image_line}\n\n{markdown}"
    image_refs.append(
        ImageRef(
            filename=file_name,
            original_ref=ref_path,
            mime_type=_detect_content_type(request.file_content),
            image_data=request.file_content,
            is_original=True,
        )
    )
    return markdown, image_refs


def _resolve_zip_entry(
    image_path: str, markdown_dir: str, entries: Mapping[str, zipfile.ZipInfo]
) -> Optional[zipfile.ZipInfo]:
    candidates = [image_path.replace("\\", "/")]
    decoded = image_path
    try:
        from urllib.parse import unquote

        decoded = unquote(image_path)
    except Exception:
        pass
    if decoded not in candidates:
        candidates.append(decoded)
    for candidate in candidates:
        candidate = candidate.removeprefix("./")
        if candidate in entries:
            return entries[candidate]
        if markdown_dir and markdown_dir != "." and f"{markdown_dir}/{candidate}" in entries:
            return entries[f"{markdown_dir}/{candidate}"]
    return None


def extract_markdown_zip(zip_data: bytes) -> tuple[str, list[ImageRef]]:
    """Read the shallowest Markdown file and its referenced image entries."""

    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_data))
    except (OSError, zipfile.BadZipFile) as exc:
        raise MinerUReaderError(f"open zip: {exc}") from exc
    with archive:
        entries = {info.filename: info for info in archive.infolist()}
        markdown_files = [name for name in entries if name.endswith(".md")]
        if not markdown_files:
            raise MinerUReaderError("no .md file found in zip")
        markdown_files.sort(key=lambda name: (name.count("/"), name))
        markdown_name = markdown_files[0]
        markdown = archive.read(entries[markdown_name]).decode("utf-8")
        markdown_dir = str(PurePosixPath(markdown_name).parent)
        if markdown_dir == ".":
            markdown_dir = ""

        refs: list[ImageRef] = []
        seen: set[str] = set()
        for image_path in _image_references(markdown):
            if (
                image_path in seen
                or image_path.startswith(("http://", "https://", "data:"))
            ):
                continue
            seen.add(image_path)
            entry = _resolve_zip_entry(image_path, markdown_dir, entries)
            if entry is None:
                continue
            data = archive.read(entry)
            mime_type = mimetypes.guess_type(entry.filename)[0] or "image/png"
            refs.append(
                ImageRef(
                    filename=PurePosixPath(entry.filename).name,
                    original_ref=image_path,
                    mime_type=mime_type,
                    image_data=data,
                )
            )
        return markdown, refs


def _image_references(markdown: str) -> list[str]:
    # Reuse the same path matcher as the result helpers without exposing its
    # private regular expressions as part of the transport API.
    from .mineru_result import extract_image_refs_from_content

    return extract_image_refs_from_content(markdown)


class MinerUV1Client:
    """MinerU 4.x upload → job → poll → zip client."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        job_timeout: float = DEFAULT_MINERU_TIMEOUT,
        *,
        session: Optional[requests.Session] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        _validate_endpoint(self.base_url)
        self.api_key = (api_key or "").strip()
        self.job_timeout = job_timeout
        self.poll_initial = 2.0
        self.poll_max = 30.0
        self.api_timeout = MINERU_V1_API_TIMEOUT
        self.max_zip_bytes = MINERU_V1_MAX_ZIP_BYTES
        self.cancel_budget = MINERU_V1_CANCEL_BUDGET
        self._session, self._owns_session = _new_session(session)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def _url(self, path: str) -> str:
        return urljoin(self.base_url.rstrip("/") + "/", path.lstrip("/"))

    def _headers(self, *, auth: bool = True) -> dict[str, str]:
        if auth and self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        return {}

    def _json_request(
        self,
        method: str,
        path: str,
        payload: Optional[Mapping[str, Any]],
        deadline: float,
    ) -> dict[str, Any]:
        url = self._url(path)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MinerUTimeoutError(f"MinerU {method} {path} timed out")
        timeout = min(self.api_timeout, remaining)
        kwargs: dict[str, Any] = {
            "headers": self._headers(),
            "timeout": timeout,
            "stream": True,
        }
        if payload is not None:
            kwargs["json"] = dict(payload)
            kwargs["headers"] = {**kwargs["headers"], "Content-Type": "application/json"}
        try:
            response = self._session.request(method, url, **kwargs)
        except requests.Timeout as exc:
            raise MinerUTimeoutError(f"MinerU {method} {path} timed out") from exc
        except requests.RequestException as exc:
            raise MinerUReaderError(f"{method} {path}: {exc}") from exc
        try:
            body = _read_response_limited(response, 16 << 20)
            if response.status_code < 200 or response.status_code >= 300:
                raise MinerUReaderError(
                    f"MinerU API status {response.status_code}: "
                    f"{_error_message(body) or _truncate(body.decode(errors='replace'), 500)}"
                )
            try:
                decoded = json.loads(body)
            except (TypeError, ValueError) as exc:
                raise MinerUReaderError(f"decode {method} {path} response: {exc}") from exc
            if not isinstance(decoded, dict):
                raise MinerUReaderError(f"decode {method} {path} response: expected object")
            return decoded
        finally:
            response.close()

    def _same_origin(self, target: str) -> bool:
        base = urlsplit(self.base_url)
        candidate = urlsplit(target)
        return (
            base.scheme.lower() == candidate.scheme.lower()
            and base.hostname == candidate.hostname
            and _effective_port(base) == _effective_port(candidate)
        )

    def _upload(self, content: bytes, file_name: str, deadline: float) -> str:
        digest = hashlib.sha256(content).hexdigest()
        created = self._json_request(
            "POST",
            "/v1/uploads",
            {
                "filename": file_name,
                "bytes": len(content),
                "mime_type": _mime_type(file_name),
                "purpose": "parse",
                "sha256sum": digest,
            },
            deadline,
        )
        status = created.get("status")
        if status == "completed":
            file_info = created.get("file")
            if not isinstance(file_info, Mapping) or not file_info.get("id"):
                raise MinerUReaderError("upload completed without file id")
            return str(file_info["id"])
        if status != "pending":
            raise MinerUReaderError(f"unexpected upload status {status!r}")
        upload_id = str(created.get("id", ""))
        upload_url = str(created.get("upload_url", ""))
        if not upload_id or not upload_url:
            raise MinerUReaderError("pending upload missing id or upload_url")
        target = urljoin(self.base_url.rstrip("/") + "/", upload_url)
        _validate_endpoint(target)
        method = str(created.get("upload_method") or "PUT").upper()
        headers = {
            str(key): str(value)
            for key, value in (created.get("upload_headers") or {}).items()
        }
        if self._same_origin(target):
            headers.update(self._headers())
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MinerUTimeoutError("MinerU upload timed out")
        timeout = min(self.job_timeout, remaining)
        try:
            response = self._session.request(
                method, target, data=content, headers=headers, timeout=timeout
            )
        except requests.Timeout as exc:
            raise MinerUTimeoutError("MinerU upload timed out") from exc
        except requests.RequestException as exc:
            raise MinerUReaderError(f"upload bytes: {exc}") from exc
        try:
            if response.status_code >= 300:
                raise MinerUReaderError(
                    f"upload bytes status {response.status_code}: "
                    f"{_truncate(response.text, 300)}"
                )
        finally:
            response.close()

        completed = self._json_request(
            "POST",
            f"/v1/uploads/{requests.utils.quote(upload_id, safe='')}/complete",
            {"sha256sum": digest},
            deadline,
        )
        file_info = completed.get("file")
        if not isinstance(file_info, Mapping) or not file_info.get("id"):
            raise MinerUReaderError(
                f"complete upload returned no file id (status {completed.get('status')!r})"
            )
        return str(file_info["id"])

    def _create_job(self, file_id: str, tier: str, ocr_mode: str, deadline: float) -> str:
        payload: dict[str, Any] = {
            "files": [{"source": {"type": "file_id", "file_id": file_id}}],
            "output_formats": ["zip"],
        }
        if tier:
            payload["tier"] = tier
        if ocr_mode:
            payload["ocr_mode"] = ocr_mode
        job = self._json_request("POST", "/v1/parse/jobs", payload, deadline)
        job_id = str(job.get("job_id", ""))
        if not job_id:
            raise MinerUReaderError("response has no job_id")
        return job_id

    def _wait_job(self, job_id: str, deadline: float) -> dict[str, Any]:
        interval = self.poll_initial
        while True:
            job = self._json_request(
                "GET",
                f"/v1/parse/jobs/{requests.utils.quote(job_id, safe='')}",
                None,
                deadline,
            )
            status = str(job.get("status", ""))
            if status in {"completed", "partial", "failed", "canceled"}:
                return job
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"parse job {job_id} timed out")
            time.sleep(min(interval, remaining))
            interval = min(interval * 2, self.poll_max)

    def _cancel_job(self, job_id: str) -> None:
        deadline = time.monotonic() + self.cancel_budget
        try:
            self._json_request(
                "DELETE",
                f"/v1/parse/jobs/{requests.utils.quote(job_id, safe='')}",
                None,
                deadline,
            )
        except Exception:
            return

    @staticmethod
    def _zip_output(job: Mapping[str, Any]) -> str:
        files = job.get("files")
        if not isinstance(files, list) or not files:
            raise MinerUReaderError(
                f"parse job {job.get('job_id', '')} ended {job.get('status', '')} without file results"
            )
        file_info = files[0] if isinstance(files[0], Mapping) else {}
        if file_info.get("status") != "completed":
            error = file_info.get("error")
            reason = str(job.get("status", ""))
            if isinstance(error, Mapping):
                reason = f"{error.get('code', '')}: {error.get('message', '')}".strip(": ") or reason
            raise MinerUReaderError(
                f"parse job {job.get('job_id', '')} {job.get('status', '')}: {reason}"
            )
        outputs = file_info.get("output_files")
        zip_ref = outputs.get("zip") if isinstance(outputs, Mapping) else None
        if not isinstance(zip_ref, Mapping) or not zip_ref.get("file_id"):
            raise MinerUReaderError(
                f"parse job {job.get('job_id', '')} completed without zip output"
            )
        return str(zip_ref["file_id"])

    def _download_file(self, file_id: str, deadline: float) -> bytes:
        url = self._url(f"/v1/files/{requests.utils.quote(file_id, safe='')}/content")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise MinerUTimeoutError("MinerU artifact download timed out")
        timeout = min(self.job_timeout, remaining)
        try:
            response = self._session.get(
                url, headers=self._headers(), timeout=timeout, stream=True
            )
        except requests.Timeout as exc:
            raise MinerUTimeoutError("MinerU artifact download timed out") from exc
        except requests.RequestException as exc:
            raise MinerUReaderError(f"download zip artifact: {exc}") from exc
        try:
            if response.status_code != 200:
                body = _read_response_limited(response, 4 << 10)
                raise MinerUReaderError(
                    f"MinerU API status {response.status_code}: "
                    f"{_error_message(body) or _truncate(body.decode(errors='replace'), 500)}"
                )
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=64 << 10):
                if not chunk:
                    continue
                chunks.append(bytes(chunk))
                total += len(chunk)
                if total > self.max_zip_bytes:
                    raise MinerUReaderError(
                        f"artifact exceeds {self.max_zip_bytes} bytes"
                    )
            data = b"".join(chunks)
            if len(data) > self.max_zip_bytes:
                raise MinerUReaderError(f"artifact exceeds {self.max_zip_bytes} bytes")
            return data
        finally:
            response.close()

    def parse(
        self, content: bytes, file_name: str, *, tier: str = "", ocr_mode: str = ""
    ) -> tuple[str, list[ImageRef]]:
        markdown, image_refs, _ = self.parse_with_layout(
            content, file_name, tier=tier, ocr_mode=ocr_mode
        )
        return markdown, image_refs

    def parse_with_layout(
        self, content: bytes, file_name: str, *, tier: str = "", ocr_mode: str = ""
    ) -> tuple[str, list[ImageRef], Optional[bytes]]:
        deadline = time.monotonic() + self.job_timeout
        job_id = ""
        try:
            file_id = self._upload(content, file_name, deadline)
            job_id = self._create_job(file_id, tier, ocr_mode, deadline)
            job = self._wait_job(job_id, deadline)
            zip_data = self._download_file(self._zip_output(job), deadline)
            markdown, refs = extract_markdown_zip(zip_data)
            return markdown, refs, extract_mineru_content_list_from_zip(zip_data)
        except TimeoutError as exc:
            if job_id:
                self._cancel_job(job_id)
            raise MinerUReaderError(str(exc)) from exc
        except MinerUReaderError:
            raise


def _effective_port(parsed: Any) -> str:
    if parsed.port:
        return str(parsed.port)
    return {"http": "80", "https": "443"}.get(parsed.scheme.lower(), "")


class MinerUReader:
    """Read via MinerU legacy ``/file_parse`` or V1 job API."""

    def __init__(
        self,
        overrides: Optional[Mapping[str, str]] = None,
        *,
        session: Optional[requests.Session] = None,
    ) -> None:
        values = dict(overrides or {})
        self.endpoint = str(values.get("mineru_endpoint", "")).strip().rstrip("/")
        self.timeout = _env_timeout("WEKNORA_MINERU_TIMEOUT", DEFAULT_MINERU_TIMEOUT)
        self.api_key = str(values.get("mineru_server_api_key", "")).strip()
        self.tier = resolve_mineru_tier(values.get("mineru_tier", ""))
        self.backend = _string_or(values.get("mineru_model", ""), "pipeline")
        self.vlm_server_url = str(values.get("mineru_vlm_server_url", ""))
        self.formula_enable = _parse_bool(values.get("mineru_enable_formula", ""), True)
        self.table_enable = _parse_bool(values.get("mineru_enable_table", ""), True)
        legacy_ocr = None
        if "mineru_enable_ocr" in values:
            legacy_ocr = _parse_bool(values.get("mineru_enable_ocr", ""), True)
        self.parse_method = resolve_mineru_parse_method(
            values.get("mineru_parse_method", ""), legacy_ocr
        )
        self.language = _string_or(values.get("mineru_language", ""), "ch")
        self._session, self._owns_session = _new_session(session)

    def close(self) -> None:
        if self._owns_session:
            self._session.close()

    def _legacy_parse(
        self, request: ReadRequest, *, timeout: Optional[float] = None
    ) -> ReadResult:
        request_timeout = self.timeout if timeout is None else timeout
        upload_name = mineru_upload_file_name(request.file_name, request.file_type)
        fields = {
            "return_md": "true",
            "return_images": "true",
            "table_enable": str(self.table_enable).lower(),
            "formula_enable": str(self.formula_enable).lower(),
            "parse_method": self.parse_method,
            "start_page_id": "0",
            "end_page_id": "99999",
            "backend": self.backend,
            "response_format_zip": "false",
            "return_middle_json": "false",
            "return_model_output": "false",
            "return_content_list": "true",
        }
        if self.language:
            fields["lang_list"] = self.language
        if self.vlm_server_url and (
            self.backend.startswith("vlm-http-client")
            or self.backend.startswith("hybrid-http-client")
        ):
            fields["server_url"] = self.vlm_server_url
        url = self.endpoint + "/file_parse"
        try:
            response = self._session.post(
                url,
                data=fields,
                files={"files": (upload_name, request.file_content, _mime_type(upload_name))},
                timeout=request_timeout,
            )
        except requests.Timeout as exc:
            raise MinerUTimeoutError("MinerU file_parse timed out") from exc
        except requests.RequestException as exc:
            raise MinerUReaderError(f"MinerU file_parse: HTTP request: {exc}") from exc
        try:
            body = response.content
            if response.status_code != 200:
                raise MinerUReaderError(
                    f"MinerU API status {response.status_code}: {_truncate(body.decode(errors='replace'), 500)}"
                )
            markdown, images, result_key = parse_mineru_file_parse_response(
                body, upload_name
            )
            content_list = extract_mineru_content_list_from_response(body, result_key)
        finally:
            response.close()
        markdown = normalize_mineru_markdown(markdown)
        image_refs, markdown = process_mineru_images(markdown, images)
        markdown, image_refs = _ensure_original_image_ref(request, markdown, image_refs)
        return ReadResult(
            markdown_content=markdown,
            image_refs=image_refs or None,
            source_blocks=mineru_source_blocks(markdown, content_list, request.file_type)
            or None,
        )

    def _v1_parse(
        self, request: ReadRequest, *, timeout: Optional[float] = None
    ) -> ReadResult:
        job_timeout = self.timeout if timeout is None else timeout
        client = MinerUV1Client(
            self.endpoint,
            self.api_key,
            job_timeout,
            session=self._session,
        )
        markdown, image_refs, content_list = client.parse_with_layout(
            request.file_content,
            mineru_upload_file_name(request.file_name, request.file_type),
            tier=self.tier,
            ocr_mode=self.parse_method,
        )
        markdown = normalize_mineru_markdown(markdown)
        markdown, image_refs = _ensure_original_image_ref(request, markdown, image_refs)
        return ReadResult(
            markdown_content=markdown,
            image_refs=image_refs or None,
            source_blocks=mineru_source_blocks(markdown, content_list, request.file_type)
            or None,
        )

    def read(self, request: ReadRequest, *, timeout: Optional[float] = None) -> ReadResult:
        if not self.endpoint:
            return ReadResult(error="MinerU endpoint is not configured")
        try:
            _validate_endpoint(self.endpoint)
            if self.vlm_server_url:
                _validate_endpoint(self.vlm_server_url)
        except MinerUReaderError as exc:
            return ReadResult(error=str(exc))
        if not request.file_content:
            return ReadResult(error="no file content provided")
        effective_timeout = self.timeout
        if timeout is not None and timeout > 0:
            effective_timeout = min(effective_timeout, timeout)
        protocol_timeout = min(MINERU_V1_API_TIMEOUT, effective_timeout)
        protocol = detect_mineru_protocol(
            self._session, self.endpoint, timeout=protocol_timeout
        )
        if protocol == MINERU_PROTOCOL_V1:
            return self._v1_parse(request, timeout=effective_timeout)
        return self._legacy_parse(request, timeout=effective_timeout)


def ping_mineru(
    endpoint: str,
    api_key: str = "",
    *,
    session: Optional[requests.Session] = None,
) -> tuple[bool, str]:
    """Check reachability and V1 authentication for registry availability."""

    endpoint = (endpoint or "").strip().rstrip("/")
    if not endpoint:
        return False, "MinerU endpoint is not configured"
    try:
        _validate_endpoint(endpoint)
        owned_session, owns = _new_session(session)
        try:
            protocol = detect_mineru_protocol(owned_session, endpoint, timeout=5.0)
            if protocol == MINERU_PROTOCOL_V1:
                response = owned_session.get(
                    endpoint + "/v1/parse/jobs?limit=1",
                    headers={"Authorization": f"Bearer {api_key.strip()}"}
                    if api_key.strip()
                    else {},
                    timeout=5.0,
                )
                try:
                    if response.status_code == 401:
                        return False, "MinerU API Key is invalid" if api_key.strip() else "MinerU API Key is required"
                    if response.status_code >= 400:
                        return False, f"MinerU service returned status {response.status_code}"
                finally:
                    response.close()
                return True, ""
            response = owned_session.get(endpoint + "/docs", timeout=5.0)
            try:
                return (
                    (True, "")
                    if response.status_code < 400
                    else (False, f"MinerU service returned status {response.status_code}")
                )
            finally:
                response.close()
        finally:
            if owns:
                owned_session.close()
    except (MinerUReaderError, requests.RequestException) as exc:
        return False, str(exc)


__all__ = [
    "DEFAULT_MINERU_TIMEOUT",
    "MINERU_PROTOCOL_LEGACY",
    "MINERU_PROTOCOL_V1",
    "MinerUReader",
    "MinerUReaderError",
    "MinerUTimeoutError",
    "MinerUV1Client",
    "detect_mineru_protocol",
    "extract_markdown_zip",
    "ping_mineru",
    "resolve_mineru_tier",
]
