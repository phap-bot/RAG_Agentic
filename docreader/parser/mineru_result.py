"""Pure response and image normalization helpers for MinerU.

The HTTP reader is deliberately outside this module.  These helpers mirror the
legacy MinerU response contract and can be tested without a running service.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
from pathlib import PurePosixPath
import re
from typing import Any, Mapping, Optional
from urllib.parse import unquote

from docreader.client.domain_reader import ImageRef


_FILE_TYPE_RE = re.compile(r"^[a-z0-9]+$")
_DATA_URI_RE = re.compile(r"^data:image/(\w+);base64,(.+)$")
_MARKDOWN_IMAGE_RE = re.compile(
    r"!\[(.*?)\]\(([^()\n]*(?:\([^)]*\)[^()\n]*)*)\)"
)
_HTML_IMAGE_RE = re.compile(
    r"(?i)<img\b([^>]*?)\ssrc\s*=\s*['\"]([^'\"]+)['\"]([^>]*)>"
)
_ESCAPED_IMAGE_RE = re.compile(
    r"!\\\[(.*?)\\?\]\(([^()\n]*(?:\([^)]*\)[^()\n]*)*)\)"
)
_ESCAPED_HEADING_RE = re.compile(r"(?m)^\\(#{1,6})(\s+)")


def resolve_mineru_parse_method(
    method: str = "", legacy_ocr_enabled: Optional[bool] = None
) -> str:
    """Normalize explicit MinerU mode, preserving the legacy OCR toggle."""

    normalized = (method or "").strip().lower()
    if normalized in {"auto", "ocr", "txt"}:
        return normalized
    if legacy_ocr_enabled is False:
        return "txt"
    return "auto"


def clean_mineru_file_type(file_type: str) -> str:
    value = (file_type or "").strip().lower().lstrip(".")
    return value if _FILE_TYPE_RE.fullmatch(value) else ""


def mineru_upload_file_name(file_name: str = "", file_type: str = "") -> str:
    """Sanitize the multipart filename and add a safe extension when needed."""

    clean_name = (file_name or "").strip().replace("\\", "/")
    clean_name = PurePosixPath(clean_name).name
    clean_name = clean_name.replace("\r", "").replace("\n", "").replace("\x00", "").strip()
    if clean_name and clean_name not in {".", "..", "/"}:
        if "." not in clean_name:
            clean_type = clean_mineru_file_type(file_type)
            if clean_type:
                return f"{clean_name}.{clean_type}"
        return clean_name
    clean_type = clean_mineru_file_type(file_type)
    return f"document.{clean_type}" if clean_type else "document"


def mineru_result_stem(upload_file_name: str) -> str:
    name = PurePosixPath(upload_file_name or "").name
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return "" if not stem or stem == "." else stem


def mineru_result_lookup_keys(upload_file_name: str) -> list[str]:
    keys: list[str] = []
    stem = mineru_result_stem(upload_file_name)
    if stem:
        keys.append(stem)
    keys.extend(("document", "files"))
    return keys


def parse_mineru_file_parse_response(
    response_body: bytes | str | Mapping[str, Any], upload_file_name: str
) -> tuple[str, dict[str, str], str]:
    """Select the first usable MinerU result entry.

    The returned tuple is ``(markdown, images, result_key)``.  Invalid JSON or
    an absent/empty result envelope is treated as an empty parse result, like
    the Go reader's non-error fallback. Malformed JSON raises ``ValueError``
    because the Go parser returns a decode error to its caller.
    """

    try:
        if isinstance(response_body, Mapping):
            envelope = response_body
        else:
            raw = response_body.encode() if isinstance(response_body, str) else response_body
            envelope = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError("decode MinerU response") from exc
    results = envelope.get("results") if isinstance(envelope, Mapping) else None
    if not isinstance(results, Mapping) or not results:
        return "", {}, ""

    def usable(entry: Any) -> bool:
        return isinstance(entry, Mapping) and bool(entry.get("md_content") or entry.get("images"))

    for key in mineru_result_lookup_keys(upload_file_name):
        entry = results.get(key)
        if usable(entry):
            return (
                str(entry.get("md_content") or ""),
                _image_map(entry.get("images")),
                str(key),
            )
    for key, entry in results.items():
        if usable(entry):
            return (
                str(entry.get("md_content") or ""),
                _image_map(entry.get("images")),
                str(key),
            )
    return "", {}, ""


def _image_map(value: Any) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): str(item) for key, item in value.items() if isinstance(item, str)}


def normalize_mineru_markdown(content: str) -> str:
    """Undo only over-escaping that breaks downstream image/source matching."""

    content = _ESCAPED_IMAGE_RE.sub(r"![\1](\2)", content)
    return _ESCAPED_HEADING_RE.sub(r"\1\2", content)


def normalize_mineru_image_path(path: str) -> str:
    value = (path or "").strip()
    if not value:
        return ""
    decoded = unquote(value)
    if decoded:
        value = decoded
    for prefix in ("./", "/", "images/"):
        if value.startswith(prefix):
            value = value[len(prefix) :]
    return value


def extract_image_refs_from_content(content: str) -> list[str]:
    refs = [match.group(2).strip() for match in _MARKDOWN_IMAGE_RE.finditer(content)]
    refs.extend(match.group(2) for match in _HTML_IMAGE_RE.finditer(content))
    return refs


def mineru_image_original_refs(markdown: str, image_path: str) -> list[str]:
    normalized_target = normalize_mineru_image_path(image_path)
    if not normalized_target:
        return []
    seen: set[str] = set()
    matched: list[str] = []
    for reference in extract_image_refs_from_content(markdown):
        if normalize_mineru_image_path(reference) != normalized_target or reference in seen:
            continue
        seen.add(reference)
        matched.append(reference)
    return matched


def _decode_standard_base64(value: str) -> Optional[bytes]:
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError, TypeError):
        return None


def process_mineru_images(
    markdown: str, images: Mapping[str, str]
) -> tuple[list[ImageRef], str]:
    """Decode referenced MinerU image payloads without rewriting Markdown."""

    refs: list[ImageRef] = []
    for image_path, encoded in images.items():
        matched = mineru_image_original_refs(markdown, image_path)
        if not matched:
            continue

        extension = ""
        payload = encoded
        data_match = _DATA_URI_RE.fullmatch(encoded)
        if data_match:
            extension = data_match.group(1)
            payload = data_match.group(2)
        data = _decode_standard_base64(payload)
        if data is None:
            continue
        if not extension:
            extension = PurePosixPath(image_path).suffix.lstrip(".") or "png"
        mime_type = mimetypes.guess_type(f"image.{extension}")[0] or "image/png"
        for original_ref in matched:
            refs.append(
                ImageRef(
                    filename=image_path,
                    original_ref=original_ref,
                    mime_type=mime_type,
                    image_data=data,
                )
            )
    return refs, markdown


__all__ = [
    "clean_mineru_file_type",
    "extract_image_refs_from_content",
    "mineru_image_original_refs",
    "mineru_result_lookup_keys",
    "mineru_result_stem",
    "mineru_upload_file_name",
    "normalize_mineru_image_path",
    "normalize_mineru_markdown",
    "parse_mineru_file_parse_response",
    "process_mineru_images",
    "resolve_mineru_parse_method",
]
