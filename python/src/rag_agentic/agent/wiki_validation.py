"""Validation helpers for model supplied Wiki identifiers."""

from __future__ import annotations


def normalize_and_validate_wiki_slug(raw: str) -> str:
    """Normalize a page slug and reject characters the Wiki router cannot use."""
    slug = raw.strip().lower().replace(" ", "-")
    if not slug:
        raise ValueError("slug is required and must be non-empty")
    if "//" in slug or slug.startswith("/") or slug.endswith("/"):
        raise ValueError(f"invalid slug {raw!r}: '/' separators are malformed")
    for character in slug:
        if (
            "a" <= character <= "z"
            or "0" <= character <= "9"
            or character in "-/"
            or "\u4e00" <= character <= "\u9fff"
        ):
            continue
        raise ValueError(
            f"invalid slug {raw!r}: character {character!r} is not allowed "
            "(use lowercase letters, digits, '-', '/', or CJK)"
        )
    return slug


__all__ = ["normalize_and_validate_wiki_slug"]
