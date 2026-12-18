"""Decode text handled directly by the Go simple-format reader."""

from __future__ import annotations


def decode_text_content(data: bytes) -> str:
    """Decode UTF-8, BOM-marked UTF-16, legacy Chinese/Windows text, or Latin-1.

    Valid UTF-8 is returned byte-for-byte as Unicode, including a UTF-8 BOM.
    Legacy encoding detection follows Go's textencoding.Decode candidate order.
    """
    if not isinstance(data, bytes):
        raise TypeError("text content must be bytes")

    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return data.decode("utf-16", errors="replace")
        except (LookupError, UnicodeError):
            pass
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass

    for encoding in ("gb18030", "cp1252"):
        decoded = data.decode(encoding, errors="replace")
        if "\ufffd" not in decoded:
            return decoded
    return data.decode("latin-1")


__all__ = ["decode_text_content"]
