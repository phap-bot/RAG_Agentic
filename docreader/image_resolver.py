"""Image reference resolution and storage boundary.

This module ports the Go ``docparser.ImageResolver`` responsibility.  Parser
code produces markdown plus inline image bytes; this boundary is responsible
for replacing resolvable references with storage URLs.  Concrete storage
backends stay outside the module behind ``FileService``.
"""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
import html
import io
import logging
import os
import posixpath
import re
import struct
import threading
from typing import Any, Optional, Protocol
from urllib.parse import urlsplit
import uuid

import requests
from PIL import Image

from docreader.client.domain_reader import ImageRef, ReadResult
from docreader.client.http_reader import _PinnedHTTPAdapter
from docreader.parser.image_parser import detect_image_mime
from docreader.utils.ssrf import is_ssrf_safe_url

logger = logging.getLogger(__name__)

MIN_IMAGE_DIMENSION = 64
MIN_IMAGE_BYTES = 512
MAX_REMOTE_IMAGE_SIZE = 10 * 1024 * 1024
MAX_REMOTE_IMAGES = 30
REMOTE_IMAGE_FETCH_TIMEOUT = 15.0
INLINE_IMAGE_ROLLBACK_TIMEOUT_SECONDS = 5.0


class FileService(Protocol):
    """Minimum storage contract required by the resolver."""

    def save_bytes(
        self, data: bytes, tenant_id: int, file_name: str, temp: bool = False
    ) -> str:
        ...

    def delete_file(self, storage_ref: str, *, timeout: float) -> None:
        ...


@dataclass
class StoredImage:
    original_ref: str
    serving_url: str
    mime_type: str
    source_locators: Any = None


class ImageStorageError(RuntimeError):
    """An inline image could not be persisted during document resolution."""


@dataclass(frozen=True)
class MarkdownImageTargetSpan:
    image_start: int
    target_start: int
    target_end: int


def is_icon_image(data: bytes) -> bool:
    """Filter small icons using decoded dimensions, then byte size fallback."""

    is_emf = len(data) >= 44 and struct.unpack_from("<I", data, 40)[0] == 0x464D4520
    is_wmf = len(data) >= 4 and struct.unpack_from("<I", data, 0)[0] == 0x9AC6CDD7
    if is_emf or is_wmf:
        return len(data) < MIN_IMAGE_BYTES and not _has_large_metafile_bounds(data)

    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception:
        return len(data) < MIN_IMAGE_BYTES and not _has_large_metafile_bounds(data)
    return width < MIN_IMAGE_DIMENSION and height < MIN_IMAGE_DIMENSION


def _has_large_metafile_bounds(data: bytes) -> bool:
    """Read EMF/WMF headers so compact full-size diagrams are not discarded."""
    if (
        len(data) >= 88
        and struct.unpack_from("<I", data, 0)[0] == 1
        and struct.unpack_from("<I", data, 40)[0] == 0x464D4520
    ):
        header_size = struct.unpack_from("<I", data, 4)[0]
        if (
            header_size < 88
            or header_size > len(data)
            or struct.unpack_from("<I", data, 48)[0] != len(data)
        ):
            return False
        left, top, right, bottom = struct.unpack_from("<4i", data, 8)
        width = right - left + 1
        height = bottom - top + 1
        return width > 0 and height > 0 and max(width, height) >= MIN_IMAGE_DIMENSION

    if (
        len(data) < 46
        or struct.unpack_from("<I", data, 0)[0] != 0x9AC6CDD7
        or struct.unpack_from("<H", data, 24)[0] != 9
    ):
        return False

    wmf_bytes = len(data) - 22
    if wmf_bytes % 2 or struct.unpack_from("<I", data, 28)[0] != wmf_bytes // 2:
        return False
    checksum = 0
    for offset in range(0, 20, 2):
        checksum ^= struct.unpack_from("<H", data, offset)[0]
    units_per_inch = struct.unpack_from("<H", data, 14)[0]
    if checksum != struct.unpack_from("<H", data, 20)[0] or units_per_inch == 0:
        return False
    x_min, y_min, x_max, y_max = struct.unpack_from("<4h", data, 6)
    width = x_max - x_min
    height = y_max - y_min
    return (
        width > 0
        and height > 0
        and max(width, height) * 96 >= MIN_IMAGE_DIMENSION * units_per_inch
    )


def ext_from_mime(mime_type: str) -> str:
    return {
        "image/png": ".png",
        "image/jpeg": ".jpg",
        "image/gif": ".gif",
        "image/webp": ".webp",
        "image/bmp": ".bmp",
        "image/svg+xml": ".svg",
    }.get(mime_type, "")


def ext_from_url_path(raw_url: str) -> str:
    """Match Go's path.Ext(path.Base(rawURL)), including query behavior."""

    extension = posixpath.splitext(posixpath.basename(raw_url))[1].lower()
    return extension if extension in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"} else ""


def is_provider_scheme(value: str) -> bool:
    return value.startswith(("local://", "minio://", "cos://", "tos://", "s3://", "obs://"))


def _is_markdown_space(char: str) -> bool:
    return char in " \t\n\r"


def _is_escaped(value: str, position: int) -> bool:
    backslashes = 0
    position -= 1
    while position >= 0 and value[position] == "\\":
        backslashes += 1
        position -= 1
    return backslashes % 2 == 1


def _find_markdown_image_alt_end(markdown: str, start: int) -> int:
    for position in range(start, len(markdown) - 1):
        if (
            markdown[position] == "]"
            and markdown[position + 1] == "("
            and not _is_escaped(markdown, position)
        ):
            return position
    return -1


def _find_markdown_image_target_end(markdown: str, start: int) -> tuple[int, bool]:
    depth = 1
    in_angle = False
    seen_non_space = False
    quote = ""
    position = start
    while position < len(markdown):
        char = markdown[position]
        if char == "\\":
            position += 2
            continue
        if not seen_non_space and not _is_markdown_space(char):
            seen_non_space = True
            if char == "<":
                in_angle = True
                position += 1
                continue
        if in_angle:
            if char == ">":
                in_angle = False
            position += 1
            continue
        if quote:
            if char == quote:
                quote = ""
            position += 1
            continue
        if char in {'"', "'"} and position > start and _is_markdown_space(markdown[position - 1]):
            quote = char
            position += 1
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return position, True
        position += 1
    return 0, False


def scan_markdown_image_targets(markdown: str) -> list[MarkdownImageTargetSpan]:
    spans: list[MarkdownImageTargetSpan] = []
    position = 0
    while position + 1 < len(markdown):
        if (
            markdown[position] != "!"
            or markdown[position + 1] != "["
            or _is_escaped(markdown, position)
        ):
            position += 1
            continue
        alt_end = _find_markdown_image_alt_end(markdown, position + 2)
        if alt_end < 0:
            position += 1
            continue
        target_start = alt_end + 2
        target_end, ok = _find_markdown_image_target_end(markdown, target_start)
        if not ok:
            position = alt_end + 1
            continue
        spans.append(MarkdownImageTargetSpan(position, target_start, target_end))
        position = target_end + 1
    return spans


def strip_markdown_images(markdown: str) -> str:
    spans = scan_markdown_image_targets(markdown)
    if not spans:
        return markdown
    chunks: list[str] = []
    last = 0
    for span in spans:
        if span.image_start < last:
            continue
        chunks.append(markdown[last : span.image_start])
        last = min(span.target_end + 1, len(markdown))
    chunks.append(markdown[last:])
    return "".join(chunks)


def _trim_markdown_bounds(value: str, start: int, end: int) -> tuple[int, int]:
    while start < end and _is_markdown_space(value[start]):
        start += 1
    while end > start and _is_markdown_space(value[end - 1]):
        end -= 1
    return start, end


def _markdown_title_has_blank_line(title: str) -> bool:
    return any(line.strip(" \t") == "" for line in title.split("\n"))


def _parse_markdown_title_suffix(value: str) -> tuple[int, bool]:
    _, end = _trim_markdown_bounds(value, 0, len(value))
    if end == 0:
        return 0, False
    if value[end - 1] in {'"', "'"}:
        quote = value[end - 1]
        for position in range(end - 2, -1, -1):
            if value[position] != quote or _is_escaped(value, position):
                continue
            if position == 0 or not _is_markdown_space(value[position - 1]):
                return 0, False
            if _markdown_title_has_blank_line(value[position + 1 : end - 1]):
                return 0, False
            return position, True
    elif value[end - 1] == ")":
        depth = 0
        for position in range(end - 2, -1, -1):
            if _is_escaped(value, position):
                continue
            if value[position] == ")":
                depth += 1
            elif value[position] == "(":
                if depth == 0:
                    if position == 0 or not _is_markdown_space(value[position - 1]):
                        return 0, False
                    if _markdown_title_has_blank_line(value[position + 1 : end - 1]):
                        return 0, False
                    return position, True
                depth -= 1
    return 0, False


def _is_empty_or_title_suffix(value: str) -> bool:
    start, end = _trim_markdown_bounds(value, 0, len(value))
    if start == end:
        return True
    title_start, ok = _parse_markdown_title_suffix(value[:end])
    return ok and all(_is_markdown_space(char) for char in value[:title_start])


def split_markdown_image_target(
    raw_target: str, ref_map: dict[str, ImageRef]
) -> tuple[str, int, int, bool]:
    start, end = _trim_markdown_bounds(raw_target, 0, len(raw_target))
    if start >= end:
        return "", 0, 0, False
    trimmed = raw_target[start:end]
    if trimmed in ref_map:
        return trimmed, start, end, True
    if raw_target[start] == "<":
        close = -1
        for position in range(start + 1, end):
            if raw_target[position] == ">" and not _is_escaped(raw_target, position):
                close = position
                break
        if close < 0:
            return "", 0, 0, False
        path = raw_target[start + 1 : close]
        if path not in ref_map or not _is_empty_or_title_suffix(raw_target[close + 1 : end]):
            return "", 0, 0, False
        return path, start + 1, close, True
    title_start, ok = _parse_markdown_title_suffix(trimmed)
    if not ok:
        return "", 0, 0, False
    path_end = start + title_start
    while path_end > start and _is_markdown_space(raw_target[path_end - 1]):
        path_end -= 1
    if path_end == start:
        return "", 0, 0, False
    path = raw_target[start:path_end]
    if path not in ref_map:
        return "", 0, 0, False
    return path, start, path_end, True


def clean_base64_payload(payload: str) -> str:
    return payload.replace("\n", "").replace("\r", "").replace("\t", "").replace(" ", "")


def decode_base64_flexible(payload: str) -> bytes:
    payload = clean_base64_payload(payload)
    attempts = [payload, payload.replace("-", "+").replace("_", "/")]
    for candidate in attempts:
        for padded in (candidate, candidate + "=" * (-len(candidate) % 4)):
            try:
                return base64.b64decode(padded, validate=True)
            except (binascii.Error, ValueError):
                continue
    raise ValueError("invalid base64 image payload")


def sniff_image_mime(data: bytes) -> str:
    if len(data) < 4:
        return ""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF"):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return ""


_LINKED_IMAGE_RE = re.compile(
    r"\[!\[([^\]]*)\]\(([^()\s]*(?:\([^)]*\)[^()\s]*)*)\)\]"
    r"\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)"
)
_MARKDOWN_IMAGE_RE = re.compile(r"!\[(.*?)\]\(([^()\s]*(?:\([^)]*\)[^()\s]*)*)\)")
_MARKDOWN_DATA_URI_RE = re.compile(
    r"!\[(.*?)\]\((?i:(data:image/[^;]+;base64,\s*[^)]+))\)"
)
_HTML_DATA_URI_RE = re.compile(
    r"(?i)<img\s[^>]*?src\s*=\s*[\"'](data:image/[^;]+;base64,[^\"']+)[\"'][^>]*?/?\s*>"
)
_HTML_IMAGE_RE = re.compile(r"(?i)<img\b([^>]*?)\ssrc\s*=\s*['\"]([^'\"]+)['\"]([^>]*)>")
_BARE_DATA_URI_RE = re.compile(r"(?i)data:image/([^;\s]+);base64,([A-Za-z0-9+/=]{100,})")
_BARE_BASE64_RE = re.compile(r"base64,([A-Za-z0-9+/=]{200,})")


def unwrap_linked_images(markdown: str) -> str:
    return _LINKED_IMAGE_RE.sub(r"![\1](\2)", markdown)


def parse_image_data_uri(data_uri: str) -> tuple[str, str, bool]:
    separator = ";base64,"
    lowered = data_uri.lower()
    index = lowered.find(separator)
    if index < 0:
        return "", "", False
    meta = data_uri[:index].strip()
    prefix = "data:image/"
    if not meta.lower().startswith(prefix):
        return "", "", False
    subtype = meta[len(prefix) :].strip()
    payload = data_uri[index + len(separator) :].strip()
    if not payload:
        return "", "", False
    return f"image/{subtype.lower()}", payload, True


def _is_remote_http_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _html_attr_src(raw: str) -> str:
    source = html.unescape(raw.strip())
    split = source.find("://")
    if split > 0:
        source = source[:split].lower() + source[split:]
    return source


def _is_whitelisted_image_host(raw_url: str) -> bool:
    configured = os.environ.get("IMAGE_HOST_KEEP_URL", "").strip()
    if not configured:
        return False
    parsed = urlsplit(raw_url)
    if not parsed.netloc:
        return False
    host = parsed.netloc.lower()
    hostname = (parsed.hostname or "").lower()
    return any(
        value.strip().lower() in {host, hostname}
        for value in configured.split(",")
        if value.strip()
    )


def _cancelled(cancel_event: Optional[threading.Event]) -> bool:
    return cancel_event is not None and cancel_event.is_set()


class ImageResolver:
    """Resolve inline/remote image references through a storage protocol."""

    def __init__(self, http_session: Optional[requests.Session] = None) -> None:
        self._owns_session = http_session is None
        self._http = http_session if http_session is not None else requests.Session()
        if self._owns_session:
            self._http.trust_env = False
            self._http.max_redirects = 5
            adapter = _PinnedHTTPAdapter(max_retries=0)
            self._http.mount("http://", adapter)
            self._http.mount("https://", adapter)

    def close(self) -> None:
        if self._owns_session:
            self._http.close()

    @staticmethod
    def _save(
        file_service: FileService,
        data: bytes,
        tenant_id: int,
        file_name: str,
    ) -> Optional[str]:
        try:
            return file_service.save_bytes(data, tenant_id, file_name, False)
        except Exception as exc:
            logger.warning("failed to save image %s: %s", file_name, exc)
            return None

    @staticmethod
    def _save_inline(
        file_service: FileService,
        data: bytes,
        tenant_id: int,
        file_name: str,
        original_ref: str,
        mime_type: str,
        operation: str,
        saved_inline: Optional[list[StoredImage]],
    ) -> StoredImage:
        try:
            serving_url = file_service.save_bytes(data, tenant_id, file_name, False)
        except Exception as exc:
            raise ImageStorageError(f"{operation}: {exc}") from exc
        stored = StoredImage(original_ref, serving_url, mime_type)
        if saved_inline is not None:
            saved_inline.append(stored)
        return stored

    @staticmethod
    def _rollback_inline_images(
        file_service: FileService, images: list[StoredImage]
    ) -> None:
        for image in images:
            try:
                file_service.delete_file(
                    image.serving_url,
                    timeout=INLINE_IMAGE_ROLLBACK_TIMEOUT_SECONDS,
                )
            except Exception as exc:
                logger.warning(
                    "failed to rollback inline image %s: %s", image.serving_url, exc
                )

    def _save_referenced_image(
        self,
        ref_path: str,
        ref_map: dict[str, ImageRef],
        saved_refs: dict[str, StoredImage],
        file_service: FileService,
        tenant_id: int,
    ) -> Optional[StoredImage]:
        if ref_path in saved_refs:
            return saved_refs[ref_path]
        ref = ref_map.get(ref_path)
        if ref is None or not ref.image_data:
            return None
        if not ref.is_original and is_icon_image(ref.image_data):
            return None
        if ref.filename and (cached := saved_refs.get("__filename__:" + ref.filename)):
            stored = StoredImage(ref_path, cached.serving_url, cached.mime_type)
            saved_refs[ref_path] = stored
            return stored
        extension = ext_from_mime(ref.mime_type) or os.path.splitext(ref.filename)[1] or ".png"
        serving_url = self._save(
            file_service,
            ref.image_data,
            tenant_id,
            str(uuid.uuid4()) + extension,
        )
        if serving_url is None:
            return None
        stored = StoredImage(ref_path, serving_url, ref.mime_type)
        saved_refs[ref_path] = stored
        if ref.filename:
            saved_refs["__filename__:" + ref.filename] = stored
        return stored

    @staticmethod
    def _append_stored(images: list[StoredImage], stored: StoredImage) -> None:
        if not any(
            image.original_ref == stored.original_ref and image.serving_url == stored.serving_url
            for image in images
        ):
            images.append(stored)

    def resolve_and_store(
        self,
        result: ReadResult,
        file_service: FileService,
        tenant_id: int,
    ) -> tuple[str, list[StoredImage]]:
        markdown = unwrap_linked_images(result.markdown_content)
        saved_inline: list[StoredImage] = []
        try:
            markdown, images = self.resolve_data_uri_images(
                markdown, file_service, tenant_id, _saved_inline=saved_inline
            )
            markdown, html_images = self.resolve_html_data_uri_images(
                markdown, file_service, tenant_id, _saved_inline=saved_inline
            )
            images.extend(html_images)
            markdown, bare_images = self.resolve_bare_base64_content(
                markdown, file_service, tenant_id, _saved_inline=saved_inline
            )
            images.extend(bare_images)
        except Exception:
            self._rollback_inline_images(file_service, saved_inline)
            raise
        if not result.image_refs:
            return markdown, images

        ref_map = {ref.original_ref: ref for ref in result.image_refs}
        saved_refs: dict[str, StoredImage] = {}
        matches = scan_markdown_image_targets(markdown)
        for match in reversed(matches):
            raw_target = markdown[match.target_start : match.target_end]
            ref_path, path_start, path_end, ok = split_markdown_image_target(raw_target, ref_map)
            if not ok or ref_path.startswith(("http://", "https://")) or is_provider_scheme(ref_path):
                continue
            stored = self._save_referenced_image(
                ref_path, ref_map, saved_refs, file_service, tenant_id
            )
            if stored is None:
                continue
            self._append_stored(images, stored)
            absolute_start = match.target_start + path_start
            absolute_end = match.target_start + path_end
            markdown = markdown[:absolute_start] + stored.serving_url + markdown[absolute_end:]

        markdown, html_images = self.resolve_relative_html_images(
            markdown, file_service, tenant_id, ref_map, saved_refs
        )
        images.extend(html_images)
        return markdown, images

    def resolve_data_uri_images(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        _saved_inline: Optional[list[StoredImage]] = None,
    ) -> tuple[str, list[StoredImage]]:
        markdown = unwrap_linked_images(markdown)
        matches = list(_MARKDOWN_DATA_URI_RE.finditer(markdown))
        images: list[StoredImage] = []
        processed = 0
        for match in reversed(matches):
            if processed >= MAX_REMOTE_IMAGES:
                break
            data_uri = match.group(2)
            mime_type, payload, ok = parse_image_data_uri(data_uri)
            if not ok:
                continue
            try:
                data = decode_base64_flexible(payload)
            except ValueError:
                continue
            if len(data) > MAX_REMOTE_IMAGE_SIZE:
                continue
            if is_icon_image(data):
                markdown = markdown[: match.start()] + markdown[match.end() :]
                continue
            extension = ext_from_mime(mime_type) or ".png"
            stored = self._save_inline(
                file_service,
                data,
                tenant_id,
                str(uuid.uuid4()) + extension,
                data_uri,
                mime_type,
                "save Markdown data URI image",
                _saved_inline,
            )
            images.append(stored)
            start, end = match.start(2), match.end(2)
            markdown = markdown[:start] + stored.serving_url + markdown[end:]
            processed += 1
        return markdown, images

    def resolve_html_data_uri_images(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        _saved_inline: Optional[list[StoredImage]] = None,
    ) -> tuple[str, list[StoredImage]]:
        matches = list(_HTML_DATA_URI_RE.finditer(markdown))
        images: list[StoredImage] = []
        processed = 0
        for match in reversed(matches):
            if processed >= MAX_REMOTE_IMAGES:
                break
            data_uri = match.group(1)
            mime_type, payload, ok = parse_image_data_uri(data_uri)
            if not ok:
                continue
            try:
                data = decode_base64_flexible(payload)
            except ValueError:
                continue
            if len(data) > MAX_REMOTE_IMAGE_SIZE:
                continue
            if is_icon_image(data):
                markdown = markdown[: match.start()] + markdown[match.end() :]
                continue
            extension = ext_from_mime(mime_type) or ".png"
            stored = self._save_inline(
                file_service,
                data,
                tenant_id,
                str(uuid.uuid4()) + extension,
                "html-img-data-uri",
                mime_type,
                "save HTML data URI image",
                _saved_inline,
            )
            images.append(stored)
            markdown = (
                markdown[: match.start()]
                + f"![image]({stored.serving_url})"
                + markdown[match.end() :]
            )
            processed += 1
        return markdown, images

    def resolve_relative_html_images(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        ref_map: dict[str, ImageRef],
        saved_refs: dict[str, StoredImage],
    ) -> tuple[str, list[StoredImage]]:
        images: list[StoredImage] = []
        matches = list(_HTML_IMAGE_RE.finditer(markdown))
        for match in reversed(matches):
            src = match.group(2).strip()
            if (
                not src
                or src.startswith(("http://", "https://"))
                or is_provider_scheme(src)
                or src.lower().startswith("data:image/")
            ):
                continue
            stored = self._save_referenced_image(
                src, ref_map, saved_refs, file_service, tenant_id
            )
            if stored is None:
                continue
            self._append_stored(images, stored)
            markdown = markdown[: match.start(2)] + stored.serving_url + markdown[match.end(2) :]
        return markdown, images

    def resolve_bare_base64_content(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        _saved_inline: Optional[list[StoredImage]] = None,
    ) -> tuple[str, list[StoredImage]]:
        markdown, first = self._resolve_bare_data_uris(
            markdown, file_service, tenant_id, _saved_inline=_saved_inline
        )
        markdown, second = self._resolve_bare_base64_prefix(
            markdown, file_service, tenant_id, _saved_inline=_saved_inline
        )
        return markdown, first + second

    def _resolve_bare_data_uris(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        _saved_inline: Optional[list[StoredImage]] = None,
    ) -> tuple[str, list[StoredImage]]:
        matches = list(_BARE_DATA_URI_RE.finditer(markdown))
        images: list[StoredImage] = []
        processed = 0
        for match in reversed(matches):
            if processed >= MAX_REMOTE_IMAGES:
                break
            if match.start() > 0 and markdown[match.start() - 1] in {'"', "'"}:
                continue
            inside_wrapper = match.start() > 0 and markdown[match.start() - 1] == "("
            mime_type = "image/" + match.group(1).lower()
            try:
                data = decode_base64_flexible(match.group(2))
            except ValueError:
                continue
            if len(data) > MAX_REMOTE_IMAGE_SIZE:
                continue
            if is_icon_image(data):
                markdown = markdown[: match.start()] + markdown[match.end() :]
                continue
            stored = self._save_inline(
                file_service,
                data,
                tenant_id,
                str(uuid.uuid4()) + (ext_from_mime(mime_type) or ".png"),
                "bare-data-uri",
                mime_type,
                "save bare data URI image",
                _saved_inline,
            )
            images.append(stored)
            replacement = (
                stored.serving_url
                if inside_wrapper
                else f"![image]({stored.serving_url})"
            )
            markdown = markdown[: match.start()] + replacement + markdown[match.end() :]
            processed += 1
        return markdown, images

    def _resolve_bare_base64_prefix(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        _saved_inline: Optional[list[StoredImage]] = None,
    ) -> tuple[str, list[StoredImage]]:
        matches = list(_BARE_BASE64_RE.finditer(markdown))
        images: list[StoredImage] = []
        processed = 0
        for match in reversed(matches):
            if processed >= MAX_REMOTE_IMAGES or (match.start() > 0 and markdown[match.start() - 1] == ";"):
                continue
            try:
                data = decode_base64_flexible(match.group(1))
            except ValueError:
                continue
            if len(data) > MAX_REMOTE_IMAGE_SIZE:
                continue
            mime_type = sniff_image_mime(data)
            if not mime_type or is_icon_image(data):
                if mime_type and is_icon_image(data):
                    markdown = markdown[: match.start()] + markdown[match.end() :]
                continue
            stored = self._save_inline(
                file_service,
                data,
                tenant_id,
                str(uuid.uuid4()) + (ext_from_mime(mime_type) or ".png"),
                "bare-base64",
                mime_type,
                "save bare base64 image",
                _saved_inline,
            )
            images.append(stored)
            markdown = (
                markdown[: match.start()]
                + f"![image]({stored.serving_url})"
                + markdown[match.end() :]
            )
            processed += 1
        return markdown, images

    def _download_image(self, url: str) -> tuple[bytes, str]:
        try:
            response = self._http.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; WeKnora/1.0)"},
                timeout=REMOTE_IMAGE_FETCH_TIMEOUT,
                allow_redirects=True,
                stream=True,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"HTTP GET: {exc}") from exc
        try:
            if response.status_code != 200:
                raise RuntimeError(f"unexpected status {response.status_code}")
            content_type = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            if not content_type:
                content_type = "application/octet-stream"
            if not content_type.startswith("image/") and content_type != "application/octet-stream":
                raise RuntimeError(f"non-image content type: {content_type}")
            chunks: list[bytes] = []
            size = 0
            for chunk in response.iter_content(chunk_size=64 * 1024):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_REMOTE_IMAGE_SIZE:
                    raise RuntimeError(f"image exceeds {MAX_REMOTE_IMAGE_SIZE} bytes limit")
                chunks.append(chunk)
            data = b"".join(chunks)
            if content_type == "application/octet-stream":
                content_type = detect_image_mime(data)
                if not content_type.startswith("image/"):
                    raise RuntimeError(f"downloaded data is not an image (sniffed: {content_type})")
            return data, content_type
        finally:
            response.close()

    def _fetch_and_store_remote(
        self,
        url: str,
        file_service: FileService,
        tenant_id: int,
    ) -> Optional[StoredImage]:
        whitelisted = _is_whitelisted_image_host(url)
        if not whitelisted:
            safe, reason = is_ssrf_safe_url(url)
            if not safe:
                logger.warning("skipped remote image %s: blocked by SSRF policy: %s", url, reason)
                return None
        try:
            data, mime_type = self._download_image(url)
        except Exception as exc:
            logger.warning("skipped remote image %s: download: %s", url, exc)
            return None
        if is_icon_image(data):
            return None
        if whitelisted:
            return StoredImage(url, url, mime_type)
        extension = ext_from_mime(mime_type) or ext_from_url_path(url) or ".png"
        serving_url = self._save(file_service, data, tenant_id, str(uuid.uuid4()) + extension)
        if serving_url is None:
            return None
        return StoredImage(url, serving_url, mime_type)

    def _resolve_remote_pass(
        self,
        markdown: str,
        pattern: re.Pattern[str],
        syntax: str,
        file_service: FileService,
        tenant_id: int,
        cancel_event: Optional[threading.Event],
    ) -> tuple[str, list[StoredImage]]:
        matches = list(pattern.finditer(markdown))
        images: list[StoredImage] = []
        resolved = 0
        for match in reversed(matches):
            raw_url = match.group(2)
            image_url = _html_attr_src(raw_url) if syntax == "html" else raw_url
            if not _is_remote_http_url(image_url):
                continue
            if _cancelled(cancel_event):
                break
            if resolved >= MAX_REMOTE_IMAGES:
                continue
            stored = self._fetch_and_store_remote(image_url, file_service, tenant_id)
            if stored is None:
                continue
            images.append(stored)
            markdown = markdown[: match.start(2)] + stored.serving_url + markdown[match.end(2) :]
            resolved += 1
        return markdown, images

    def resolve_remote_images(
        self,
        markdown: str,
        file_service: FileService,
        tenant_id: int,
        *,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[str, list[StoredImage]]:
        markdown = unwrap_linked_images(markdown)
        markdown, markdown_images = self._resolve_remote_pass(
            markdown,
            _MARKDOWN_IMAGE_RE,
            "markdown",
            file_service,
            tenant_id,
            cancel_event,
        )
        markdown, html_images = self._resolve_remote_pass(
            markdown,
            _HTML_IMAGE_RE,
            "html",
            file_service,
            tenant_id,
            cancel_event,
        )
        return markdown, markdown_images + html_images


__all__ = [
    "FileService",
    "ImageResolver",
    "MarkdownImageTargetSpan",
    "StoredImage",
    "clean_base64_payload",
    "decode_base64_flexible",
    "ext_from_mime",
    "ext_from_url_path",
    "is_icon_image",
    "is_provider_scheme",
    "parse_image_data_uri",
    "scan_markdown_image_targets",
    "sniff_image_mime",
    "split_markdown_image_target",
    "strip_markdown_images",
    "unwrap_linked_images",
]
