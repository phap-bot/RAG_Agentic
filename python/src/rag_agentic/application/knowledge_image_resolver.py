"""Image ingestion primitives for permanent knowledge documents.

This module contains the Python port of Tencent/WeKnora's
``docparser.ImageResolver`` for inline images and parser-provided image refs.
Remote image fetching remains a separate resolver pass. Upstream attribution
and license terms are in the repository LICENSE.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
import logging
import os
from pathlib import Path
import re
from threading import Event
from typing import Protocol
from urllib.parse import urlsplit
from uuid import uuid4

from PIL import Image, ImageSequence, UnidentifiedImageError

from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient

_MAX_IMAGE_BYTES = 10 * 1024 * 1024
_MAX_INLINE_IMAGES = 1000
_MAX_INLINE_BYTES = 100 * 1024 * 1024
_MAX_INLINE_IMAGE_PIXELS = 16 * 1024 * 1024
_MAX_INLINE_GIF_PIXELS = 32 * 1024 * 1024
_MAX_INLINE_GIF_FRAMES = 256
_MAX_MULTIMODAL_IMAGES = 30
_MAX_REMOTE_IMAGES = 30
_MAX_REMOTE_IMAGE_BYTES = 10 * 1024 * 1024
_REMOTE_IMAGE_TIMEOUT = 15.0
_IMAGE_OMITTED = "[image omitted]"
_PROVIDER_SCHEMES = ("local://", "minio://", "cos://", "tos://", "s3://", "obs://")
_LINKED_MARKDOWN_IMAGE = re.compile(
    r"\[(!\[[^\]]*\]\([^()\s]*(?:\([^)]*\)[^()\s]*)*\))\]"
    r"\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)"
)
_HTML_CODE = re.compile(r"(?is)<pre\b[^>]*>.*?</pre\s*>|<code\b[^>]*>.*?</code\s*>")
_HTML_DATA_URI_IMAGE = re.compile(
    r"(?i)<img\s[^>]*?src\s*=\s*[\"'](data:image/[^;<>]+;base64,[^\"'<>]+)"
    r"[\"'][^>]*?/?\s*>"
)
_HTML_IMAGE_SRC = re.compile(r"(?i)<img\b([^>]*?)\ssrc\s*=\s*['\"]([^'\"]+)['\"]([^>]*)>")
_MARKDOWN_IMAGE = re.compile(r"!\[(.*?)\]\(([^()\s]*(?:\([^)]*\)[^()\s]*)*)\)")
_BARE_DATA_URI = re.compile(
    r"(?i)data:image/([^;\s]+);base64,[ \t\r\n]*([^\r\n\s\"'<>)]{1,})"
)
_BARE_BASE64_PREFIX = re.compile(
    r"base64,[ \t\r\n]*([^\r\n\s\"'<>)]{32,})"
)
_UNRESOLVED_IMAGE_DATA_URI = re.compile(
    r"(?i)data:image/[^;\s\"'<>)]*;base64,\s*[^\s\"'<>)]{1,}"
)
_UNRESOLVED_BARE_BASE64_IMAGE = re.compile(r"(?i)base64,([A-Za-z0-9+/_=-]{64,})")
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
logger = logging.getLogger(__name__)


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


class AmbiguousInlineImageError(ValueError):
    """A damaged multiline Base64 image cannot be split safely from prose."""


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


def resolve_bare_base64_content(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    *,
    quota: InlineImageQuota | None = None,
    id_factory: Callable[[], str] | None = None,
) -> tuple[str, list[StoredImage]]:
    """Resolve standalone data URIs and remaining ``base64,`` image payloads.

    The two syntaxes have independent multimodal budgets but share the
    document storage quota passed by the caller. Ambiguous truncated multiline
    image data raises ``AmbiguousInlineImageError`` so ingestion can retain the
    original content instead of silently discarding possible prose.
    """
    image_quota = quota or InlineImageQuota()
    create_id = id_factory or (lambda: str(uuid4()))
    stored_images: list[StoredImage] = []

    try:
        markdown, _ = _resolve_bare_data_uris(
            markdown, file_service, tenant_id, image_quota, create_id, stored_images
        )
        markdown, _ = _resolve_bare_base64_prefixes(
            markdown, file_service, tenant_id, image_quota, create_id, stored_images
        )
    except (AmbiguousInlineImageError, ImageStorageError):
        for image in stored_images:
            try:
                file_service.delete_file(image.serving_url, timeout=5.0)
            except Exception:
                pass
        raise

    return markdown, stored_images


def resolve_and_store(
    result: object,
    file_service: ImageFileService,
    tenant_id: int,
    *,
    id_factory: Callable[[], str] | None = None,
) -> tuple[str, list[StoredImage]]:
    """Resolve parser images and inline image syntax for a document result.

    Pass order, best-effort parser-image storage, path reuse, and final image
    ordering follow ``docparser.ImageResolver.ResolveAndStore``. Inline passes
    share one storage quota; parser-provided image bytes do not consume it.
    """
    markdown = _result_field(result, "markdown_content", "") or ""
    image_refs = list(_result_field(result, "image_refs", ()) or ())
    quota = InlineImageQuota()
    create_id = id_factory or (lambda: str(uuid4()))
    images: list[StoredImage] = []
    inline_images: list[StoredImage] = []

    markdown = unwrap_linked_markdown_images(markdown)
    try:
        markdown, inline = resolve_markdown_data_uri_images(
            markdown, file_service, tenant_id, quota=quota, id_factory=create_id
        )
        images.extend(inline)
        inline_images.extend(inline)

        markdown, inline = resolve_html_data_uri_images(
            markdown, file_service, tenant_id, quota=quota, id_factory=create_id
        )
        images.extend(inline)
        inline_images.extend(inline)

        markdown, inline = resolve_bare_base64_content(
            markdown, file_service, tenant_id, quota=quota, id_factory=create_id
        )
        images.extend(inline)
        inline_images.extend(inline)
    except (AmbiguousInlineImageError, ImageStorageError):
        _rollback_stored_images(file_service, inline_images)
        raise

    if not image_refs:
        return markdown, sort_images_by_position(markdown, images)

    ref_map = {
        _result_field(reference, "original_ref", ""): reference
        for reference in image_refs
    }
    saved_refs: dict[str, StoredImage] = {}
    for match in reversed(scan_markdown_image_targets(markdown)):
        raw_target = markdown[match.target_start : match.target_end]
        split = _split_markdown_image_target(raw_target, ref_map)
        if split is None:
            continue
        ref_path, path_start, path_end = split
        if ref_path.startswith(("http://", "https://")) or _is_provider_scheme(ref_path):
            continue

        stored = _save_referenced_image(
            file_service,
            tenant_id,
            ref_path,
            ref_map,
            saved_refs,
            create_id,
        )
        if stored is None:
            continue
        _append_stored_image(images, stored)
        absolute_start = match.target_start + path_start
        absolute_end = match.target_start + path_end
        markdown = markdown[:absolute_start] + stored.serving_url + markdown[absolute_end:]

    markdown, relative_images = _resolve_relative_html_images(
        markdown, file_service, tenant_id, ref_map, saved_refs, create_id
    )
    images.extend(relative_images)
    return markdown, sort_images_by_position(markdown, images)


def has_unresolved_inline_image_payload(markdown: str) -> bool:
    """Detect image-looking Base64 still present at the chunking boundary.

    Fenced, inline, and HTML code examples are ignored, as are ordinary
    ``base64,`` examples that do not decode to a recognizable image.
    """
    if not re.search(r"base64,", markdown, re.IGNORECASE):
        return False
    protected = markdown_code_literal_ranges(markdown)
    if protected:
        chars = list(markdown)
        for start, end in protected:
            for index in range(start, end):
                if chars[index] != "\n":
                    chars[index] = " "
        markdown = "".join(chars)

    for match in _UNRESOLVED_IMAGE_DATA_URI.finditer(markdown):
        payload = re.split(r"base64,", match.group(), maxsplit=1, flags=re.IGNORECASE)[-1]
        if _looks_like_image_base64(payload.strip()):
            return True
    return any(
        _looks_like_image_base64(match.group(1))
        for match in _UNRESOLVED_BARE_BASE64_IMAGE.finditer(markdown)
    )


def resolve_remote_images(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    *,
    http_client: SSRFHTTPClient | None = None,
    id_factory: Callable[[], str] | None = None,
    cancellation_event: Event | None = None,
) -> tuple[str, list[StoredImage]]:
    """Fetch remote Markdown and HTML images into tenant storage.

    Each syntax gets its own 30-image budget. Invalid URLs, rejected content,
    failed downloads, and storage errors leave their source references intact;
    ingestion continues with the remaining images, matching Go's resolver.
    """
    markdown = unwrap_linked_markdown_images(markdown)
    client = http_client or SSRFHTTPClient(
        HTTPClientConfig(timeout=_REMOTE_IMAGE_TIMEOUT, max_redirects=5)
    )
    create_id = id_factory or (lambda: str(uuid4()))
    markdown, markdown_images = _resolve_remote_pass(
        markdown,
        _MARKDOWN_IMAGE,
        2,
        "markdown",
        file_service,
        tenant_id,
        client,
        create_id,
        cancellation_event,
        html_source=False,
    )
    markdown, html_images = _resolve_remote_pass(
        markdown,
        _HTML_IMAGE_SRC,
        2,
        "html",
        file_service,
        tenant_id,
        client,
        create_id,
        cancellation_event,
        html_source=True,
    )
    return markdown, markdown_images + html_images


def _resolve_remote_pass(
    markdown: str,
    pattern: re.Pattern[str],
    url_group: int,
    syntax: str,
    file_service: ImageFileService,
    tenant_id: int,
    client: SSRFHTTPClient,
    create_id: Callable[[], str],
    cancellation_event: Event | None,
    *,
    html_source: bool,
) -> tuple[str, list[StoredImage]]:
    matches = list(pattern.finditer(markdown))
    images: list[StoredImage] = []
    resolved = 0
    edits: list[tuple[int, int, str]] = []
    for match in reversed(matches):
        raw_url = match.group(url_group)
        image_url = _html_attribute_source(raw_url) if html_source else raw_url
        if not image_url.startswith(("http://", "https://")):
            continue
        if cancellation_event is not None and cancellation_event.is_set():
            logger.warning("remote image resolution cancelled")
            break
        if resolved >= _MAX_REMOTE_IMAGES:
            continue
        try:
            data, mime_type = _download_remote_image(
                client, image_url, cancellation_event=cancellation_event
            )
            if is_icon_image(data):
                logger.info("skipped %s remote image as icon", syntax)
                continue
            keep_original = _is_whitelisted_image_host(image_url)
            if keep_original:
                serving_url = image_url
            else:
                extension = _remote_extension(mime_type) or _remote_url_extension(image_url) or ".png"
                serving_url = file_service.save_bytes(
                    data, tenant_id, create_id() + extension, False
                )
        except Exception as error:
            logger.warning("skipped %s remote image %s: %s", syntax, image_url, error)
            continue

        resolved += 1
        images.append(
            StoredImage(
                original_ref=image_url,
                serving_url=serving_url,
                mime_type=mime_type,
                inline=False,
                newly_stored=False,
            )
        )
        start, end = match.span(url_group)
        edits.append((start, end, serving_url))

    # Reverse scanning preserves offsets while matching Go's source-order
    # replacement and reverse discovery order in the returned image slice.
    for start, end, replacement in edits:
        markdown = markdown[:start] + replacement + markdown[end:]
    return markdown, images


def _download_remote_image(
    client: SSRFHTTPClient,
    image_url: str,
    *,
    cancellation_event: Event | None = None,
) -> tuple[bytes, str]:
    response = client.request(
        "GET",
        image_url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; RAG_Agentic/1.0)"},
        timeout=_REMOTE_IMAGE_TIMEOUT,
        cancellation_event=cancellation_event,
    )
    try:
        mime_type = _response_mime_type(response.headers)
        if not mime_type.startswith("image/") and mime_type != "application/octet-stream":
            raise ValueError(f"non-image content type: {mime_type}")
        chunks: list[bytes] = []
        size = 0
        while size <= _MAX_REMOTE_IMAGE_BYTES:
            chunk = response.read(min(64 * 1024, _MAX_REMOTE_IMAGE_BYTES + 1 - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        body = b"".join(chunks)
        if len(body) > _MAX_REMOTE_IMAGE_BYTES:
            raise ValueError(f"image exceeds {_MAX_REMOTE_IMAGE_BYTES} bytes limit")
        if mime_type == "application/octet-stream":
            detected = sniff_inline_image_mime(body)
            if not detected:
                raise ValueError("downloaded data is not an image")
            mime_type = detected
        return body, mime_type
    finally:
        response.close()


def _response_mime_type(headers: Mapping[str, str]) -> str:
    value = next(
        (item for name, item in headers.items() if name.casefold() == "content-type"),
        "",
    )
    mime_type = value.split(";", 1)[0].strip().casefold()
    return mime_type or "application/octet-stream"


def _is_whitelisted_image_host(image_url: str) -> bool:
    try:
        parsed = urlsplit(image_url)
        host = parsed.netloc.casefold()
        hostname = (parsed.hostname or "").casefold()
    except ValueError:
        return False
    return any(
        entry and (host == entry or hostname == entry)
        for entry in (
            value.strip().casefold()
            for value in os.getenv("IMAGE_HOST_KEEP_URL", "").split(",")
        )
    )


def _html_attribute_source(raw: str) -> str:
    import html

    source = html.unescape(raw.strip()).strip()
    scheme_end = source.find("://")
    if scheme_end > 0:
        source = source[:scheme_end].lower() + source[scheme_end:]
    return source


def _remote_extension(mime_type: str) -> str:
    return _MIME_EXTENSIONS.get(mime_type, "")


def _remote_url_extension(image_url: str) -> str:
    # Go's path.Ext receives the raw URL, so a query suffix intentionally
    # prevents the extension from matching and falls back to the safe default.
    suffix = image_url.rsplit("/", 1)[-1]
    dot = suffix.rfind(".")
    extension = suffix[dot:].casefold() if dot >= 0 else ""
    return extension if extension in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".svg"} else ""


def sort_images_by_position(
    markdown: str, images: list[StoredImage]
) -> list[StoredImage]:
    """Stably order stored images by their first occurrence in final Markdown."""
    return sorted(
        images,
        key=lambda image: (
            markdown.find(image.serving_url)
            if image.serving_url and image.serving_url in markdown
            else len(markdown)
        ),
    )


class KnowledgeImageResolver:
    """Adapter for temporary previews and permanent knowledge ingestion."""

    def __init__(
        self,
        *,
        id_factory: Callable[[], str] | None = None,
        http_client: SSRFHTTPClient | None = None,
    ) -> None:
        self._id_factory = id_factory
        self._http_client = http_client

    def resolve_and_store(
        self,
        result: object,
        file_service: ImageFileService,
        tenant_id: int,
    ) -> tuple[str, list[StoredImage]]:
        return resolve_and_store(
            result,
            file_service,
            tenant_id,
            id_factory=self._id_factory,
        )

    def resolve_remote_images(
        self,
        markdown: str,
        file_service: ImageFileService,
        tenant_id: int,
        *,
        http_client: SSRFHTTPClient | None = None,
        cancellation_event: Event | None = None,
    ) -> tuple[str, list[StoredImage]]:
        return resolve_remote_images(
            markdown,
            file_service,
            tenant_id,
            http_client=http_client or self._http_client,
            id_factory=self._id_factory,
            cancellation_event=cancellation_event,
        )


def _save_referenced_image(
    file_service: ImageFileService,
    tenant_id: int,
    ref_path: str,
    ref_map: Mapping[str, object],
    saved_refs: dict[str, StoredImage],
    create_id: Callable[[], str],
) -> StoredImage | None:
    if ref_path in saved_refs:
        return saved_refs[ref_path]
    reference = ref_map.get(ref_path)
    if reference is None:
        return None
    image_data = _result_field(reference, "image_data", b"")
    if not image_data:
        return None
    data = bytes(image_data)
    is_original = bool(_result_field(reference, "is_original", False))
    if not is_original and is_icon_image(data):
        return None

    filename = _result_field(reference, "filename", "") or ""
    mime_type = _result_field(reference, "mime_type", "") or ""
    source_locators = tuple(_result_field(reference, "source_locators", ()) or ())
    filename_key = "__filename__:" + filename if filename else ""
    if filename_key and filename_key in saved_refs:
        cached = saved_refs[filename_key]
        stored = StoredImage(
            original_ref=ref_path,
            serving_url=cached.serving_url,
            mime_type=cached.mime_type,
            inline=False,
            newly_stored=False,
            source_locators=source_locators,
        )
        saved_refs[ref_path] = stored
        return stored

    extension = _MIME_EXTENSIONS.get(mime_type) or Path(filename).suffix or ".png"
    try:
        serving_url = file_service.save_bytes(
            data, tenant_id, create_id() + extension, False
        )
    except Exception:
        logger.warning("failed to save parser image %s", ref_path, exc_info=True)
        return None

    stored = StoredImage(
        original_ref=ref_path,
        serving_url=serving_url,
        mime_type=mime_type,
        inline=False,
        newly_stored=True,
        source_locators=source_locators,
    )
    saved_refs[ref_path] = stored
    if filename_key:
        saved_refs[filename_key] = stored
    return stored


def _resolve_relative_html_images(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    ref_map: Mapping[str, object],
    saved_refs: dict[str, StoredImage],
    create_id: Callable[[], str],
) -> tuple[str, list[StoredImage]]:
    matches = list(_HTML_IMAGE_SRC.finditer(markdown))
    images: list[StoredImage] = []
    for match in reversed(matches):
        source = match.group(2).strip()
        if (
            not source
            or source.startswith(("http://", "https://"))
            or _is_provider_scheme(source)
            or source.casefold().startswith("data:image/")
        ):
            continue
        stored = _save_referenced_image(
            file_service,
            tenant_id,
            source,
            ref_map,
            saved_refs,
            create_id,
        )
        if stored is None:
            continue
        _append_stored_image(images, stored)
        markdown = markdown[: match.start(2)] + stored.serving_url + markdown[match.end(2) :]
    return markdown, images


def _split_markdown_image_target(
    raw: str, ref_map: Mapping[str, object]
) -> tuple[str, int, int] | None:
    start, end = _trim_markdown_space_bounds(raw, 0, len(raw))
    if start >= end:
        return None
    trimmed = raw[start:end]
    if trimmed in ref_map:
        return trimmed, start, end

    if raw[start] == "<":
        close = next(
            (
                index
                for index in range(start + 1, end)
                if raw[index] == ">" and not _is_escaped(raw, index)
            ),
            -1,
        )
        if close < 0:
            return None
        path = raw[start + 1 : close]
        if path not in ref_map or not _empty_or_image_title_suffix(raw[close + 1 : end]):
            return None
        return path, start + 1, close

    title_start = parse_markdown_image_title_suffix(trimmed)
    if title_start is None:
        return None
    path_end = start + title_start
    while path_end > start and raw[path_end - 1] in " \t\r\n":
        path_end -= 1
    if path_end == start:
        return None
    path = raw[start:path_end]
    if path not in ref_map:
        return None
    return path, start, path_end


def _empty_or_image_title_suffix(raw: str) -> bool:
    start, end = _trim_markdown_space_bounds(raw, 0, len(raw))
    if start == end:
        return True
    title_start = parse_markdown_image_title_suffix(raw[:end])
    return title_start is not None and all(
        character in " \t\r\n" for character in raw[:title_start]
    )


def _is_provider_scheme(path: str) -> bool:
    return path.startswith(_PROVIDER_SCHEMES)


def _result_field(result: object, name: str, default: object) -> object:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _append_stored_image(images: list[StoredImage], stored: StoredImage) -> None:
    if any(
        existing.original_ref == stored.original_ref
        and existing.serving_url == stored.serving_url
        for existing in images
    ):
        return
    images.append(stored)


def _rollback_stored_images(
    file_service: ImageFileService, images: list[StoredImage]
) -> None:
    for image in images:
        try:
            file_service.delete_file(image.serving_url, timeout=5.0)
        except Exception:
            logger.warning("failed to rollback image %s", image.serving_url, exc_info=True)


def _resolve_bare_data_uris(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    quota: InlineImageQuota,
    create_id: Callable[[], str],
    tracked_images: list[StoredImage],
) -> tuple[str, list[StoredImage]]:
    code_ranges = markdown_code_literal_ranges(markdown)
    rewrites: list[tuple[int, int, str]] = []
    stored_images: list[StoredImage] = []

    for match in _BARE_DATA_URI.finditer(markdown):
        if _range_contains(code_ranges, match.start()):
            continue

        data_uri_mime = "image/" + match.group(1).casefold()
        payload_start, first_line_end = match.span(2)
        payload_end, complete, supported = _wrapped_base64_payload_end(
            markdown, payload_start, first_line_end
        )
        if not complete:
            if _has_inline_image_continuation(markdown, payload_end) and _looks_like_image_base64(
                markdown[payload_start:first_line_end]
            ):
                raise AmbiguousInlineImageError(
                    "cannot determine the end of a malformed multiline inline image; "
                    "repair or remove the image"
                )
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue

        payload = clean_base64_payload(markdown[payload_start:payload_end])
        if not payload:
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if oversized_inline_payload(payload):
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        try:
            data = decode_base64_flexible(payload)
        except ValueError:
            if len(payload) >= 64:
                rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if len(data) > _MAX_IMAGE_BYTES:
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if (
            not sniff_inline_image_mime(data)
            and data_uri_mime != "image/svg+xml"
            and len(payload) < 100
        ):
            continue
        if not supported:
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if is_icon_image(data):
            rewrites.append((match.start(), payload_end, ""))
            continue
        if not quota.permits(len(data)):
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue

        stored, replacement = _store_inline_image(
            data,
            data_uri_mime,
            "bare-data-uri",
            markdown,
            match.start(),
            payload_end,
            file_service,
            tenant_id,
            create_id,
            wrap_if_unquoted=True,
        )
        stored_images.append(stored)
        tracked_images.append(stored)
        rewrites.append(replacement)

    for index, image in enumerate(stored_images):
        image.skip_multimodal = index >= _MAX_MULTIMODAL_IMAGES
    return _apply_rewrites(markdown, rewrites), stored_images


def _resolve_bare_base64_prefixes(
    markdown: str,
    file_service: ImageFileService,
    tenant_id: int,
    quota: InlineImageQuota,
    create_id: Callable[[], str],
    tracked_images: list[StoredImage],
) -> tuple[str, list[StoredImage]]:
    code_ranges = markdown_code_literal_ranges(markdown)
    rewrites: list[tuple[int, int, str]] = []
    stored_images: list[StoredImage] = []

    for match in _BARE_BASE64_PREFIX.finditer(markdown):
        if _range_contains(code_ranges, match.start()):
            continue
        if match.start() > 0 and markdown[match.start() - 1] == ";":
            continue

        payload_start, first_line_end = match.span(1)
        payload_end, complete, supported = _wrapped_base64_payload_end(
            markdown, payload_start, first_line_end
        )
        first_payload = markdown[payload_start:first_line_end]
        if (
            not complete
            and _has_inline_image_continuation(markdown, payload_end)
            and _looks_like_image_base64(first_payload)
        ):
            raise AmbiguousInlineImageError(
                "cannot determine the end of a malformed multiline inline image; "
                "repair or remove the image"
            )

        payload = clean_base64_payload(markdown[payload_start:payload_end])
        if not payload:
            continue
        if oversized_inline_payload(payload):
            if _looks_like_image_base64(payload):
                rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        try:
            data = decode_base64_flexible(payload)
        except ValueError:
            if _looks_like_image_base64(payload):
                rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if len(data) > _MAX_IMAGE_BYTES:
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue

        mime_type = sniff_inline_image_mime(data)
        if not mime_type:
            if _looks_like_image_base64(payload):
                rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if not supported:
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue
        if is_icon_image(data):
            rewrites.append((match.start(), payload_end, ""))
            continue
        if not quota.permits(len(data)):
            rewrites.append((match.start(), payload_end, _IMAGE_OMITTED))
            continue

        stored, replacement = _store_inline_image(
            data,
            mime_type,
            "bare-base64",
            markdown,
            match.start(),
            payload_end,
            file_service,
            tenant_id,
            create_id,
            wrap_if_unquoted=False,
        )
        stored_images.append(stored)
        tracked_images.append(stored)
        rewrites.append(replacement)

    for index, image in enumerate(stored_images):
        image.skip_multimodal = index >= _MAX_MULTIMODAL_IMAGES
    return _apply_rewrites(markdown, rewrites), stored_images


def _store_inline_image(
    data: bytes,
    mime_type: str,
    original_ref: str,
    markdown: str,
    match_start: int,
    match_end: int,
    file_service: ImageFileService,
    tenant_id: int,
    create_id: Callable[[], str],
    *,
    wrap_if_unquoted: bool,
) -> tuple[StoredImage, tuple[int, int, str]]:
    extension = _MIME_EXTENSIONS.get(mime_type, ".png")
    try:
        serving_url = file_service.save_bytes(
            data, tenant_id, create_id() + extension, False
        )
    except Exception as error:
        message = {
            "bare-data-uri": "save bare data URI image",
            "bare-base64": "save bare base64 image",
        }[original_ref]
        raise ImageStorageError(f"{message}: {error}") from error

    stored = StoredImage(
        original_ref=original_ref,
        serving_url=serving_url,
        mime_type=mime_type,
    )
    if wrap_if_unquoted and match_start > 0:
        previous = markdown[match_start - 1]
        inside_wrapper = previous in "\"'(" or (
            previous == "<" and match_start >= 2 and markdown[match_start - 2] == "("
        )
        if inside_wrapper:
            return stored, (match_start, match_end, serving_url)
    return stored, (match_start, match_end, f"![image]({serving_url})")


def _wrapped_base64_payload_end(
    markdown: str, payload_start: int, payload_end: int
) -> tuple[int, bool, bool]:
    """Find the end of a complete Base64 image, including wrapped lines."""
    first_line = markdown[payload_start:payload_end].rstrip(".,;")
    payload_end = payload_start + len(first_line)
    if len(first_line) < 32 and not _looks_like_image_base64(first_line):
        return payload_end, True, False
    if not _is_strict_base64_line(first_line) or oversized_inline_payload(first_line):
        return payload_end, False, False

    first_group_end = len(first_line) // 4 * 4
    pending = first_line[first_group_end:]
    try:
        image_data = bytearray(decode_base64_flexible(first_line[:first_group_end]))
    except ValueError:
        return payload_end, False, False

    tail = _decode_tail(pending)
    if tail is None or len(tail) > _MAX_IMAGE_BYTES - len(image_data):
        return payload_end, False, False
    candidate_data = bytes(image_data) + tail
    if _might_have_inline_image_end(candidate_data):
        complete, supported = _validate_inline_image_data(candidate_data)
        if complete:
            return payload_end, True, supported

    current_end = payload_end
    while True:
        line_start = current_end
        if line_start < len(markdown) and markdown[line_start] == "\r":
            line_start += 1
        if line_start >= len(markdown) or markdown[line_start] != "\n":
            return payload_end, False, False
        line_start += 1
        newline = markdown.find("\n", line_start)
        line_end = len(markdown) if newline < 0 else newline
        candidate_line_end = line_end
        if candidate_line_end > line_start and markdown[candidate_line_end - 1] == "\r":
            candidate_line_end -= 1
        line_payload_end = candidate_line_end
        fragment = markdown[line_start:candidate_line_end]
        boundary = next(
            (index for index, character in enumerate(fragment) if character in " \t\"'<>)]"),
            None,
        )
        if boundary is not None:
            fragment = fragment[:boundary]
        fragment = fragment.rstrip(".,;")
        candidate_end = line_start + len(fragment)
        if not fragment or not _is_strict_base64_line(fragment):
            return payload_end, False, False
        if oversized_inline_payload(fragment):
            return payload_end, False, False

        encoded = pending + fragment
        complete_group_end = len(encoded) // 4 * 4
        pending = encoded[complete_group_end:]
        try:
            line_data = decode_base64_flexible(encoded[:complete_group_end])
        except ValueError:
            return payload_end, False, False
        if len(line_data) > _MAX_IMAGE_BYTES - len(image_data):
            return payload_end, False, False
        image_data.extend(line_data)

        tail = _decode_tail(pending)
        if tail is None or len(tail) > _MAX_IMAGE_BYTES - len(image_data):
            return payload_end, False, False
        candidate_data = bytes(image_data) + tail
        if _might_have_inline_image_end(candidate_data):
            complete, supported = _validate_inline_image_data(candidate_data)
            if complete:
                return candidate_end, True, supported
        if candidate_end < line_payload_end or ("=" in fragment and not pending):
            return payload_end, False, False
        current_end = candidate_end


def _decode_tail(pending: str) -> bytes | None:
    if not pending:
        return b""
    try:
        return decode_base64_flexible(pending)
    except ValueError:
        return None


def _might_have_inline_image_end(data: bytes) -> bool:
    """Cheaply screen wrapped fragments before expensive full image decoding."""
    mime_type = sniff_inline_image_mime(data[:64])
    tail = data[-64:]
    if mime_type == "image/png":
        return tail.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
    if mime_type == "image/jpeg":
        return tail.endswith(b"\xff\xd9")
    if mime_type == "image/gif":
        return data.endswith(b";")
    if mime_type == "image/webp":
        return (
            len(data) >= 12
            and int.from_bytes(data[4:8], "little") + 8 == len(data)
        )
    if mime_type == "image/bmp":
        return len(data) >= 6 and int.from_bytes(data[2:6], "little") == len(data)
    return tail.endswith((b"</svg>", b"/>"))


def _validate_inline_image_data(data: bytes) -> tuple[bool, bool]:
    """Return (complete container, safe to decode/store) like the Go validator."""
    mime_type = sniff_inline_image_mime(data)
    if mime_type == "image/svg+xml":
        valid = is_complete_inline_image(data, mime_type)
        return valid, valid

    if mime_type not in {"image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"}:
        return False, False
    if not _has_complete_raster_boundary(data, mime_type):
        return False, False

    try:
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if width <= 0 or height <= 0:
                return False, False
            if width > _MAX_INLINE_IMAGE_PIXELS // height:
                return True, False
            if mime_type == "image/gif":
                total_pixels = 0
                for index, frame in enumerate(ImageSequence.Iterator(image), start=1):
                    if index > _MAX_INLINE_GIF_FRAMES:
                        return True, False
                    total_pixels += frame.width * frame.height
                    if total_pixels > _MAX_INLINE_GIF_PIXELS:
                        return True, False
                    frame.load()
            else:
                image.load()
        return True, True
    except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return False, False


def _looks_like_image_base64(payload: str) -> bool:
    try:
        header = decode_base64_flexible(payload[:64])
    except ValueError:
        header = b""
    if sniff_inline_image_mime(header):
        return True

    limit = (_MAX_IMAGE_BYTES // 3) * 4
    try:
        data = decode_base64_flexible(payload[:limit])
    except ValueError:
        return False
    if sniff_inline_image_mime(data):
        return True
    trimmed = data.strip()
    return trimmed.startswith((b"<svg ", b"<svg>"))


def _is_strict_base64_line(value: str) -> bool:
    return all(
        character.isascii()
        and (character.isalnum() or character in "+/_=-")
        for character in value
    )


def _has_inline_image_continuation(markdown: str, end: int) -> bool:
    rest = markdown[end:].lstrip(" \t\r")
    if not rest.startswith("\n"):
        return False
    next_line = rest[1:].split("\n", 1)[0].strip()
    if not next_line or _ATX_HEADING.match(next_line):
        return False
    return not (ord(next_line[0]) >= 128 and next_line[0].isalpha())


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
    "AmbiguousInlineImageError",
    "ImageFileService",
    "ImageStorageError",
    "InlineImageQuota",
    "KnowledgeImageResolver",
    "MarkdownImageTarget",
    "StoredImage",
    "clean_base64_payload",
    "decode_base64_flexible",
    "has_unresolved_inline_image_payload",
    "is_complete_inline_image",
    "is_icon_image",
    "markdown_code_literal_ranges",
    "oversized_inline_payload",
    "parse_image_data_uri",
    "resolve_and_store",
    "resolve_bare_base64_content",
    "resolve_html_data_uri_images",
    "resolve_markdown_data_uri_images",
    "resolve_remote_images",
    "scan_markdown_image_targets",
    "sort_images_by_position",
    "sniff_inline_image_mime",
    "unwrap_linked_markdown_images",
]
