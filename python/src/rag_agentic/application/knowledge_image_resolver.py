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
_HTML_CODE = re.compile(r"(?is)<(?:pre|code)\b[^>]*>.*?</(?:pre|code)\s*>")
_FENCE_START = re.compile(r"^(?P<prefix>(?:[ \t]{0,3}>[ \t]?)*)[ \t]{0,3}(?P<fence>`{3,}|~{3,})")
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
    ranges: list[tuple[int, int]] = []
    lines = markdown.splitlines(keepends=True)
    offset = 0
    active: tuple[str, int, int] | None = None
    for line in lines:
        body = line.rstrip("\r\n")
        match = _FENCE_START.match(body)
        if active is None and match:
            active = (match.group("fence")[0], len(match.group("fence")), offset)
        elif active is not None and match is not None:
            marker, minimum, start = active
            fence = match.group("fence")
            if fence[0] == marker and len(fence) >= minimum and not body[match.end() :].strip():
                ranges.append((start, offset + len(line)))
                active = None
        offset += len(line)
    if active is not None:
        ranges.append((active[2], len(markdown)))
    for match in _HTML_CODE.finditer(markdown):
        ranges.append((match.start(), match.end()))
    ranges.extend(_inline_code_ranges(markdown, ranges))
    return _merge_ranges(ranges)


def _inline_code_ranges(markdown: str, protected: list[tuple[int, int]]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    index = 0
    while index < len(markdown):
        end = _range_end(protected, index)
        if end is not None:
            index = end
            continue
        if markdown[index] != "`" or _is_escaped(markdown, index):
            index += 1
            continue
        run = 1
        while index + run < len(markdown) and markdown[index + run] == "`":
            run += 1
        close = index + run
        found = None
        while close < len(markdown):
            close = markdown.find("`", close)
            if close < 0:
                break
            close_run = 1
            while close + close_run < len(markdown) and markdown[close + close_run] == "`":
                close_run += 1
            if close_run == run and not _is_escaped(markdown, close):
                found = close + run
                break
            close += close_run
        if found is None:
            index += run
        else:
            ranges.append((index, found))
            index = found
    return ranges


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
