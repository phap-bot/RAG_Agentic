"""Image ingestion primitives for permanent knowledge documents.

This module begins the Python port of Tencent/WeKnora's
``docparser.ImageResolver``. The current unit handles Markdown data-URI images;
HTML, bare Base64, parser references, and remote images remain separate resolver
passes. Upstream attribution and license terms are in the repository LICENSE.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
import re
from typing import Protocol
from uuid import uuid4

from PIL import Image, ImageSequence, UnidentifiedImageError

_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_INLINE_IMAGES = 1000
_MAX_INLINE_BYTES = 100 * 1024 * 1024
_MAX_INLINE_IMAGE_PIXELS = 16 * 1024 * 1024
_MAX_INLINE_GIF_PIXELS = 32 * 1024 * 1024
_MAX_INLINE_GIF_FRAMES = 256
_MAX_MULTIMODAL_IMAGES = 30
_IMAGE_OMITTED = "[image omitted]"
_LINKED_MARKDOWN_IMAGE = re.compile(
    r"\[(!\[[^\]]*\]\([^()\s]*(?:\([^)]*\)[^()\s]*)*\))\]"
    r"\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)"
)
_HTML_CODE = re.compile(r"(?is)<pre\b[^>]*>.*?</pre\s*>|<code\b[^>]*>.*?</code\s*>")
_HTML_DATA_URI_IMAGE = re.compile(
    r"(?i)<img\s[^>]*?src\s*=\s*[\"'](data:image/[^;<>]+;base64,[^\"'<>]+)"
    r"[\"'][^>]*?/?\s*>"
)
_LIST_ITEM_PREFIX = re.compile(r"^(?:[-*+]|[0-9]+[.)])[ \t]")
_ATX_HEADING = re.compile(r"^#{1,6}(?:[ \t]|$)")
_MIME_EXTENSIONS = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/gif": ".gif",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/svg+xml": ".svg",
}


class ImageFileService(Protocol):
    def save_bytes(self, data: bytes, tenant_id: int, file_name: str, temp: bool = False) -> str: ...

    def delete_file(self, storage_ref: str, *, timeout: float) -> None: ...


@dataclass(slots=True)
class StoredImage:
    """Image stored for a knowledge document and its multimodal eligibility."""

    original_ref: str
    serving_url: str
    mime_type: str
    inline: bool = True
    newly_stored: bool = True
    skip_multimodal: bool = False
    source_locators: tuple[dict[str, object], ...] = ()


@dataclass(slots=True)
class InlineImageQuota:
    """Document-wide storage quota shared by inline image syntax passes."""

    count: int = 0
    bytes: int = 0

    def permits(self, size: int) -> bool:
        if self.count >= _MAX_INLINE_IMAGES or size > _MAX_INLINE_BYTES - self.bytes:
            return False
        self.count += 1
        self.bytes += size
        return True


@dataclass(frozen=True, slots=True)
class MarkdownImageTarget:
    image_start: int
    target_start: int
    target_end: int


class ImageStorageError(RuntimeError):
    """Storage failed after zero or more inline images had already been saved."""


def resolve_markdown_data_uri_images(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    *,
    quota: InlineImageQuota | None = None,
    id_factory: Callable[[], str] | None = None,
) -> tuple[str, list[StoredImage]]:
    """Store supported Markdown ``data:image/*;base64`` targets and rewrite them.

    Code examples are ignored. Invalid or over-budget payloads are replaced
    with Go's ``[image omitted]`` marker; icons are removed. If storage fails,
    earlier saves from this call are deleted and the original Markdown stays
    intact, matching the public ResolveAndStore failure boundary.
    """
    markdown = unwrap_linked_markdown_images(markdown)
    targets = scan_markdown_image_targets(markdown)
    if not targets:
        return markdown, []
    protected = markdown_code_literal_ranges(markdown)
    edits: list[tuple[int, int, str]] = []
    stored_images: list[StoredImage] = []
    image_quota = quota or InlineImageQuota()
    create_id = id_factory or (lambda: str(uuid4()))

    try:
        for target in targets:
            if _range_contains(protected, target.image_start):
                continue
            start, end = _trim_markdown_space_bounds(markdown, target.target_start, target.target_end)
            suffix = parse_markdown_image_title_suffix(markdown[start:end])
            if suffix is not None:
                start, end = _trim_markdown_space_bounds(markdown, start, start + suffix)
            if end - start >= 2 and markdown[start] == "<" and markdown[end - 1] == ">":
                start += 1
                end -= 1
            data_uri = markdown[start:end]
            if not data_uri.casefold().startswith("data:image/") or "base64," not in data_uri.casefold():
                continue
            if "\r" in data_uri or "\n" in data_uri:
                continue

            parsed = parse_image_data_uri(data_uri)
            if parsed is None:
                edits.append((target.image_start, target.target_end + 1, _IMAGE_OMITTED))
                continue
            mime_type, encoded = parsed
            encoded = clean_base64_payload(encoded)
            if not encoded or oversized_inline_payload(encoded):
                edits.append((target.image_start, target.target_end + 1, _IMAGE_OMITTED))
                continue
            try:
                data = decode_base64_flexible(encoded)
            except ValueError:
                edits.append((target.image_start, target.target_end + 1, _IMAGE_OMITTED))
                continue
            if len(data) > _MAX_IMAGE_BYTES or not is_complete_inline_image(data, mime_type):
                edits.append((target.image_start, target.target_end + 1, _IMAGE_OMITTED))
                continue
            if is_icon_image(data):
                edits.append((target.image_start, target.target_end + 1, ""))
                continue
            if not image_quota.permits(len(data)):
                edits.append((target.image_start, target.target_end + 1, _IMAGE_OMITTED))
                continue

            extension = _MIME_EXTENSIONS.get(mime_type, ".png")
            try:
                serving_url = file_service.save_bytes(
                    data, tenant_id, create_id() + extension, False
                )
            except Exception as error:
                raise ImageStorageError(f"save data URI image: {error}") from error
            stored_images.append(
                StoredImage(
                    original_ref=data_uri,
                    serving_url=serving_url,
                    mime_type=mime_type,
                )
            )
            edits.append((start, end, serving_url))
    except ImageStorageError:
        for image in stored_images:
            try:
                file_service.delete_file(image.serving_url, timeout=5.0)
            except Exception:
                pass
        raise

    for index, image in enumerate(stored_images):
        image.skip_multimodal = index >= _MAX_MULTIMODAL_IMAGES
    return _apply_rewrites(markdown, edits), stored_images


def resolve_html_data_uri_images(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    *,
    quota: InlineImageQuota | None = None,
    id_factory: Callable[[], str] | None = None,
) -> tuple[str, list[StoredImage]]:
    """Store HTML ``img`` data-URI sources and replace each complete tag.

    HTML tags inside Markdown code literals are preserved. Invalid and
    over-budget payloads are omitted, icons are removed, and successful images
    become Markdown image references just like the Go resolver.
    """
    matches = list(_HTML_DATA_URI_IMAGE.finditer(markdown))
    if not matches:
        return markdown, []

    protected = markdown_code_literal_ranges(markdown)
    edits: list[tuple[int, int, str]] = []
    stored_images: list[StoredImage] = []
    image_quota = quota or InlineImageQuota()
    create_id = id_factory or (lambda: str(uuid4()))

    try:
        for match in matches:
            if _range_contains(protected, match.start()):
                continue

            data_uri = match.group(1)
            parsed = parse_image_data_uri(data_uri)
            if parsed is None:
                edits.append((match.start(), match.end(), _IMAGE_OMITTED))
                continue
            mime_type, encoded = parsed
            encoded = clean_base64_payload(encoded)
            if not encoded or oversized_inline_payload(encoded):
                edits.append((match.start(), match.end(), _IMAGE_OMITTED))
                continue
            try:
                data = decode_base64_flexible(encoded)
            except ValueError:
                edits.append((match.start(), match.end(), _IMAGE_OMITTED))
                continue
            if len(data) > _MAX_IMAGE_BYTES or not is_complete_inline_image(data, mime_type):
                edits.append((match.start(), match.end(), _IMAGE_OMITTED))
                continue
            if is_icon_image(data):
                edits.append((match.start(), match.end(), ""))
                continue
            if not image_quota.permits(len(data)):
                edits.append((match.start(), match.end(), _IMAGE_OMITTED))
                continue

            extension = _MIME_EXTENSIONS.get(mime_type, ".png")
            try:
                serving_url = file_service.save_bytes(
                    data, tenant_id, create_id() + extension, False
                )
            except Exception as error:
                raise ImageStorageError(f"save HTML data URI image: {error}") from error
            stored_images.append(
                StoredImage(
                    original_ref="html-img-data-uri",
                    serving_url=serving_url,
                    mime_type=mime_type,
                )
            )
            edits.append(
                (match.start(), match.end(), f"![image]({serving_url})")
            )
    except ImageStorageError:
        for image in stored_images:
            try:
                file_service.delete_file(image.serving_url, timeout=5.0)
            except Exception:
                pass
        raise

    for index, image in enumerate(stored_images):
        image.skip_multimodal = index >= _MAX_MULTIMODAL_IMAGES
    return _apply_rewrites(markdown, edits), stored_images


def scan_markdown_image_targets(markdown: str) -> list[MarkdownImageTarget]:
    """Scan complete Markdown image targets, respecting escapes and balanced parens."""
    targets: list[MarkdownImageTarget] = []
    index = 0
    while index + 1 < len(markdown):
        if markdown[index : index + 2] != "![" or _is_escaped(markdown, index):
            index += 1
            continue
        alt_end = _find_markdown_image_alt_end(markdown, index + 2)
        if alt_end < 0:
            index += 2
            continue
        target_start = alt_end + 2
        target_end = _find_markdown_image_target_end(markdown, target_start)
        if target_end is None:
            index = alt_end + 1
            continue
        targets.append(MarkdownImageTarget(index, target_start, target_end))
        index = target_end + 1
    return targets


def unwrap_linked_markdown_images(markdown: str) -> str:
    """Remove an outer Markdown link around an image, except in code literals."""
    protected = markdown_code_literal_ranges(markdown)
    rewrites = []
    for match in _LINKED_MARKDOWN_IMAGE.finditer(markdown):
        if not _range_contains(protected, match.start()):
            rewrites.append((match.start(), match.end(), match.group(1)))
    return _apply_rewrites(markdown, rewrites)


def parse_image_data_uri(data_uri: str) -> tuple[str, str] | None:
    """Parse Go-compatible image MIME and Base64 fields from a data URI."""
    boundary = data_uri.casefold().find(";base64,")
    if boundary < 0:
        return None
    metadata = data_uri[:boundary].strip()
    prefix = "data:image/"
    if not metadata.casefold().startswith(prefix):
        return None
    subtype = metadata[len(prefix) :].strip()
    encoded = data_uri[boundary + len(";base64,") :].strip()
    if not subtype or not encoded:
        return None
    return "image/" + subtype.casefold(), encoded


def clean_base64_payload(payload: str) -> str:
    return payload.translate({ord(character): None for character in "\r\n\t "})


def decode_base64_flexible(payload: str) -> bytes:
    """Accept padded/unpadded standard or URL-safe Base64, rejecting junk."""
    for altchars in (None, b"-_"):
        for candidate in (payload, payload + "=" * (-len(payload) % 4)):
            try:
                return base64.b64decode(candidate, altchars=altchars, validate=True)
            except (ValueError, base64.binascii.Error):
                continue
    raise ValueError("invalid Base64 payload")


def oversized_inline_payload(payload: str) -> bool:
    return len(payload) > ((_MAX_IMAGE_BYTES + 2) // 3) * 4


def is_complete_inline_image(data: bytes, declared_mime: str) -> bool:
    """Validate complete raster/SVG data and enforce Go's pixel/frame bounds."""
    mime_type = sniff_inline_image_mime(data)
    if not _MIME_EXTENSIONS.get(declared_mime) and not mime_type:
        return False
    if mime_type == "image/svg+xml":
        try:
            from xml.etree import ElementTree

            root = ElementTree.fromstring(data)
            return root.tag.rsplit("}", 1)[-1].casefold() == "svg"
        except Exception:
            return False
    if mime_type not in {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}:
        return False
    if not _has_complete_raster_boundary(data, mime_type):
        return False
    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if width <= 0 or height <= 0 or width > _MAX_INLINE_IMAGE_PIXELS // height:
                return False
            if mime_type == "image/gif":
                total_pixels = 0
                frames = 0
                for frame in ImageSequence.Iterator(image):
                    frames += 1
                    total_pixels += frame.width * frame.height
                    if frames > _MAX_INLINE_GIF_FRAMES or total_pixels > _MAX_INLINE_GIF_PIXELS:
                        return False
                    frame.load()
            else:
                image.load()
        return True
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return False


def is_icon_image(data: bytes) -> bool:
    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            return width < 64 and height < 64
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return len(data) < 512


def sniff_inline_image_mime(data: bytes) -> str:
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
    try:
        from xml.etree import ElementTree

        root = ElementTree.fromstring(data)
    except Exception:
        return ""
    return "image/svg+xml" if root.tag.rsplit("}", 1)[-1].casefold() == "svg" else ""


def _has_complete_raster_boundary(data: bytes, mime_type: str) -> bool:
    if mime_type == "image/png":
        return data.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
    if mime_type == "image/jpeg":
        return data.endswith(b"\xff\xd9")
    if mime_type == "image/gif":
        return data.endswith(b";")
    if mime_type == "image/webp":
        return len(data) >= 12 and int.from_bytes(data[4:8], "little") + 8 == len(data)
    if mime_type == "image/bmp":
        return len(data) >= 6 and int.from_bytes(data[2:6], "little") == len(data)
    return False


def markdown_code_literal_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return fenced, inline, and HTML code ranges protecting image examples."""
    protected = _fenced_code_ranges(markdown)
    protected.extend((match.start(), match.end()) for match in _HTML_CODE.finditer(markdown))
    protected = _merge_ranges(protected)
    protected.extend(_indented_code_ranges(markdown, protected))
    protected = _merge_ranges(protected)
    inline: list[tuple[int, int]] = []
    index = 0
    while index < len(markdown):
        end = _range_end(protected, index)
        if end is not None:
            index = end
            continue
        if markdown[index] != "`" or _is_escaped(markdown, index):
            index += 1
            continue
        run = _run_length(markdown, index, "`") - index
        close = _find_inline_code_close(markdown, protected, index + run, run)
        if close < 0:
            index += run
            continue
        inline.append((index, close + run))
        index = close + run
    return _merge_ranges(protected + inline)


def _indented_code_ranges(
    markdown: str, protected: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    list_content_indent = 0
    has_list_item = False
    blank_lines = 0
    in_paragraph = False
    line_start = 0
    while line_start < len(markdown):
        line_end = markdown.find("\n", line_start)
        if line_end < 0:
            line_end = len(markdown)
        line = markdown[line_start:line_end]
        indent = len(line) - len(line.lstrip(" \t"))
        trimmed = line.strip()
        is_indented = line.startswith("\t") or indent >= 4
        if _range_end(protected, line_start) is not None:
            in_paragraph = False
        elif is_indented and not in_paragraph and (
            not has_list_item or blank_lines >= 2 or indent >= list_content_indent
        ):
            ranges.append((line_start, line_end))
        else:
            in_paragraph = bool(trimmed) and not _ATX_HEADING.match(trimmed)

        if not trimmed:
            blank_lines += 1
            if blank_lines >= 2:
                has_list_item = False
        else:
            marker = _LIST_ITEM_PREFIX.match(trimmed)
            if marker:
                blank_lines = 0
                list_content_indent = indent + len(marker.group(0)) + 4
                has_list_item = True
            elif indent == 0:
                has_list_item = False
        if line_end == len(markdown):
            break
        line_start = line_end + 1
    return ranges


def _fenced_code_ranges(markdown: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    marker = ""
    fence_length = fence_start = fence_quote_depth = 0
    line_start = 0
    while line_start < len(markdown):
        line_end = markdown.find("\n", line_start)
        if line_end < 0:
            line_end = len(markdown)
        line = markdown[line_start:line_end]
        trimmed = line.lstrip(" \t")
        quote_depth = 0
        while trimmed.startswith(">"):
            quote_depth += 1
            trimmed = trimmed[1:].lstrip(" \t")
        if marker and quote_depth < fence_quote_depth:
            ranges.append((fence_start, line_start))
            marker = ""
        found_marker, found_length = _code_fence(trimmed)
        if not marker:
            if found_length:
                marker = found_marker
                fence_length = found_length
                fence_start = line_start
                fence_quote_depth = quote_depth
        elif (
            quote_depth == fence_quote_depth
            and found_marker == marker
            and found_length >= fence_length
            and not trimmed[found_length:].strip()
        ):
            end = line_end + (line_end < len(markdown))
            ranges.append((fence_start, end))
            marker = ""
            fence_length = 0
        if line_end == len(markdown):
            break
        line_start = line_end + 1
    if marker:
        ranges.append((fence_start, len(markdown)))
    return ranges


def _find_inline_code_close(
    markdown: str, ranges: list[tuple[int, int]], start: int, run_length: int
) -> int:
    index = start
    while index < len(markdown):
        end = _range_end(ranges, index)
        if end is not None:
            if markdown[index : min(index + 5, len(markdown))].casefold() == "<code":
                index = end
                continue
            return -1
        if markdown[index] == "\n":
            next_index = index + 1
            while next_index < len(markdown) and markdown[next_index] in " \t\r":
                next_index += 1
            if next_index < len(markdown) and markdown[next_index] == "\n":
                return -1
        if markdown[index] != "`":
            index += 1
            continue
        end = _run_length(markdown, index, "`")
        if end - index == run_length:
            return index
        index = end
    return -1


def _code_fence(line: str) -> tuple[str, int]:
    if len(line) < 3 or line[0] not in "`~":
        return "", 0
    length = _run_length(line, 0, line[0])
    return (line[0], length) if length >= 3 else ("", 0)


def _run_length(value: str, start: int, marker: str) -> int:
    end = start
    while end < len(value) and value[end] == marker:
        end += 1
    return end


def _find_markdown_image_alt_end(markdown: str, start: int) -> int:
    index = start
    while index + 1 < len(markdown):
        if markdown[index : index + 2] == "](" and not _is_escaped(markdown, index):
            return index
        index += 1
    return -1


def _find_markdown_image_target_end(markdown: str, start: int) -> int | None:
    depth = 1
    in_angle = False
    seen_non_space = False
    quote = ""
    index = start
    while index < len(markdown):
        char = markdown[index]
        if char == "\\":
            index += 2
            continue
        if not seen_non_space and char not in " \t\r\n":
            seen_non_space = True
            if char == "<":
                in_angle = True
                index += 1
                continue
        if in_angle:
            if char == ">":
                in_angle = False
            index += 1
            continue
        if quote:
            if char == quote:
                quote = ""
            index += 1
            continue
        if char in "\"'" and index > start and markdown[index - 1] in " \t\r\n":
            quote = char
            index += 1
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def parse_markdown_image_title_suffix(raw: str) -> int | None:
    _start, end = _trim_markdown_space_bounds(raw, 0, len(raw))
    if end == 0:
        return None
    if raw[end - 1] in "\"'":
        quote = raw[end - 1]
        for index in range(end - 2, -1, -1):
            if raw[index] == quote and not _is_escaped(raw, index):
                if index == 0 or raw[index - 1] not in " \t\r\n":
                    return None
                if any(not line.strip(" \t") for line in raw[index + 1 : end - 1].split("\n")):
                    return None
                return index
    if raw[end - 1] == ")":
        depth = 0
        for index in range(end - 2, -1, -1):
            if _is_escaped(raw, index):
                continue
            if raw[index] == ")":
                depth += 1
            elif raw[index] == "(":
                if depth == 0:
                    if index == 0 or raw[index - 1] not in " \t\r\n":
                        return None
                    if any(not line.strip(" \t") for line in raw[index + 1 : end - 1].split("\n")):
                        return None
                    return index
                depth -= 1
    return None


def _trim_markdown_space_bounds(raw: str, start: int, end: int) -> tuple[int, int]:
    while start < end and raw[start] in " \t\r\n":
        start += 1
    while end > start and raw[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def _apply_rewrites(markdown: str, edits: list[tuple[int, int, str]]) -> str:
    if not edits:
        return markdown
    pieces: list[str] = []
    cursor = 0
    for start, end, value in sorted(edits):
        if start < cursor:
            continue
        pieces.extend((markdown[cursor:start], value))
        cursor = end
    pieces.append(markdown[cursor:])
    return "".join(pieces)


def _is_escaped(value: str, position: int) -> bool:
    backslashes = 0
    index = position - 1
    while index >= 0 and value[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


def _range_end(ranges: list[tuple[int, int]], offset: int) -> int | None:
    return next((end for start, end in ranges if start <= offset < end), None)


def _range_contains(ranges: list[tuple[int, int]], offset: int) -> bool:
    return _range_end(ranges, offset) is not None


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


__all__ = [
    "ImageFileService",
    "ImageStorageError",
    "InlineImageQuota",
    "MarkdownImageTarget",
    "StoredImage",
    "clean_base64_payload",
    "decode_base64_flexible",
    "is_complete_inline_image",
    "is_icon_image",
    "markdown_code_literal_ranges",
    "oversized_inline_payload",
    "parse_image_data_uri",
    "resolve_markdown_data_uri_images",
    "scan_markdown_image_targets",
    "sniff_inline_image_mime",
    "unwrap_linked_markdown_images",
]
