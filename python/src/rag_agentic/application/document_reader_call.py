"""Bounded synchronous calls to the document reader service."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
import os
import re
from typing import Any, Protocol

DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS = 30 * 60
_DURATION_TOKEN = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|ms|s|m|h)")
_DURATION_SCALE = {
    "ns": Decimal("0.000000001"),
    "us": Decimal("0.000001"),
    "µs": Decimal("0.000001"),
    "ms": Decimal("0.001"),
    "s": Decimal("1"),
    "m": Decimal("60"),
    "h": Decimal("3600"),
}
_MAX_DURATION_NANOSECONDS = (1 << 63) - 1
_MIN_DURATION_NANOSECONDS = -(1 << 63)


class DocumentReader(Protocol):
    def read(self, request: Any, *, timeout: float | None = None) -> Any: ...


def resolve_docreader_call_timeout(
    caller_timeout: float | None = None,
    *,
    configured_timeout: float | None = None,
    environ: dict[str, str] | None = None,
) -> float:
    """Resolve the Go-compatible cap, bounded further by a caller deadline."""
    env = os.environ if environ is None else environ
    configured = DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS
    if configured_timeout is not None:
        try:
            configured_value = float(configured_timeout)
        except (TypeError, ValueError, OverflowError):
            configured_value = 0
        if math.isfinite(configured_value) and configured_value > 0:
            configured = configured_value
    raw = env.get("WEKNORA_DOCREADER_CALL_TIMEOUT", "").strip()
    parsed = _parse_go_duration(raw) if raw else None
    if parsed is not None and parsed > 0:
        configured = parsed

    if caller_timeout is None:
        return configured
    try:
        requested = float(caller_timeout)
    except (TypeError, ValueError, OverflowError):
        return configured
    if math.isfinite(requested) and requested > 0:
        return min(configured, requested)
    return configured


def call_document_reader(
    reader: DocumentReader,
    request: Any,
    *,
    timeout: float | None = None,
    configured_timeout: float | None = None,
) -> Any:
    """Invoke the reader with a finite deadline and reject an empty result."""
    call_timeout = resolve_docreader_call_timeout(
        timeout, configured_timeout=configured_timeout
    )
    result = reader.read(request, timeout=call_timeout)
    if result is None:
        raise RuntimeError("document parser returned no result")
    return sanitize_read_result(result)


def sanitize_read_result(result: Any) -> Any:
    """Remove invalid UTF-8 surrogates and NULs from parser text fields.

    Go's knowledge parser sanitizes every text value returned by a DocReader
    before the content reaches chunking, indexing, or tracing. Python strings
    cannot contain invalid UTF-8 byte sequences, but can contain surrogate
    code points that cannot be encoded as valid UTF-8.
    """
    for field in ("markdown_content", "image_dir_path", "error"):
        if hasattr(result, field):
            setattr(result, field, _clean_parser_text(getattr(result, field)))
    metadata = getattr(result, "metadata", None)
    if metadata is not None:
        result.metadata = {
            key: _clean_parser_text(value) for key, value in metadata.items()
        }
    for image in getattr(result, "image_refs", None) or ():
        for field in ("filename", "original_ref", "mime_type", "storage_key"):
            if hasattr(image, field):
                setattr(image, field, _clean_parser_text(getattr(image, field)))
    return result


def _clean_parser_text(value: str) -> str:
    """Match Go CleanInvalidUTF8 for text represented as a Python string."""
    return "".join(
        character
        for character in value
        if character != "\x00" and not 0xD800 <= ord(character) <= 0xDFFF
    )


def _parse_go_duration(raw: str) -> float | None:
    """Parse the positive duration syntax accepted by ``time.ParseDuration``."""
    sign = Decimal(1)
    if raw.startswith(("+", "-")):
        if raw[0] == "-":
            sign = Decimal(-1)
        raw = raw[1:]
    if raw == "0":
        return 0.0

    total = Decimal(0)
    offset = 0
    for match in _DURATION_TOKEN.finditer(raw):
        if match.start() != offset:
            return None
        try:
            total += Decimal(match.group(1)) * _DURATION_SCALE[match.group(2)]
        except InvalidOperation:
            return None
        offset = match.end()
    if offset != len(raw) or offset == 0:
        return None
    nanoseconds = int(total * Decimal(1_000_000_000)) * int(sign)
    if not _MIN_DURATION_NANOSECONDS <= nanoseconds <= _MAX_DURATION_NANOSECONDS:
        return None
    seconds = nanoseconds / 1_000_000_000
    return seconds if math.isfinite(seconds) else None


__all__ = [
    "DEFAULT_DOCREADER_CALL_TIMEOUT_SECONDS",
    "DocumentReader",
    "call_document_reader",
    "resolve_docreader_call_timeout",
    "sanitize_read_result",
]
