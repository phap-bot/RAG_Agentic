"""Decode text handled directly by the Go simple-format reader."""

from __future__ import annotations

from io import BytesIO

from rag_agentic.application.text_encoding import new_reader


def decode_text_content(data: bytes) -> str:
    """Decode UTF-8, BOM-marked UTF-16, legacy Chinese/Windows text, or Latin-1.

    Valid UTF-8 is returned byte-for-byte as Unicode, including a UTF-8 BOM.
    Legacy encoding detection follows Go's textencoding.Decode candidate order.
    """
    if not isinstance(data, bytes):
        raise TypeError("text content must be bytes")
    reader, _ = new_reader(BytesIO(data))
    return reader.read().decode("utf-8")


__all__ = ["decode_text_content"]
