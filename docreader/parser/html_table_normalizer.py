"""Normalize OCR/layout HTML tables before Markdown chunking.

PaddleOCR-VL and similar engines often emit inline ``<table>`` blocks.  A
valid table is converted to GFM when possible; tables whose row/column spans or
cell markup cannot be represented in Markdown stay HTML, with presentational
attributes removed and rows separated so downstream chunkers can split them.
"""

from __future__ import annotations

import re

from markdownify import markdownify


_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_FENCED_CODE_BLOCK_RE = re.compile(
    r"(?:```|~~~)[^\n]*\n.*?(?:```|~~~)", re.DOTALL
)
_HTML_LAYOUT_ATTR_RE = re.compile(
    r"\s+(?:style|class|align|valign|width|height|bgcolor)\s*="
    r"(?:\"[^\"]*\"|'[^']*'|[^\s>]+)",
    re.IGNORECASE | re.DOTALL,
)
_HTML_SPAN_ATTR_RE = re.compile(
    r"\b(?:row|col)span\s*=\s*[\"']?(?:[2-9]|\d{2,})", re.IGNORECASE
)
_HTML_TABLE_ROW_RE = re.compile(r"<tr\b", re.IGNORECASE)
_MARKDOWN_TABLE_SEPARATOR_RE = re.compile(
    r"^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$",
    re.MULTILINE,
)
_ESCAPED_IMAGE_RE = re.compile(
    r"!\\\[(.*?)\\?\]\(([^()\n]*(?:\([^)]*\)[^()\n]*)*)\)"
)
_TABLE_CELL_COMPLEXITY_RE = re.compile(r"<(?:br|ul|ol)\b", re.IGNORECASE)


def _index_inside_spans(position: int, spans: list[tuple[int, int]]) -> bool:
    return any(start <= position < end for start, end in spans)


def _unescape_markdown_image_syntax(content: str) -> str:
    return _ESCAPED_IMAGE_RE.sub(r"![\1](\2)", content)


def strip_html_layout_attrs(fragment: str) -> str:
    """Remove visual HTML attributes while retaining structural attributes."""

    return _HTML_LAYOUT_ATTR_RE.sub("", fragment)


def split_html_table_rows(fragment: str) -> str:
    """Put every table row on its own line without modifying tag contents."""

    locations = list(_HTML_TABLE_ROW_RE.finditer(fragment))
    if not locations:
        return fragment.strip()

    parts: list[str] = []
    last = 0
    for match in locations:
        parts.append(fragment[last : match.start()])
        if match.start() != 0 and fragment[match.start() - 1] != "\n":
            parts.append("\n")
        parts.append(fragment[match.start() : match.end()])
        last = match.end()
    parts.append(fragment[last:])
    return "".join(parts).strip()


def _fallback_html_table(block: str) -> str:
    return split_html_table_rows(strip_html_layout_attrs(block))


def _normalize_one_html_table(block: str) -> str:
    if _HTML_SPAN_ATTR_RE.search(block) or _TABLE_CELL_COMPLEXITY_RE.search(block):
        return _fallback_html_table(block)

    try:
        converted = markdownify(block, keep_inline_images_in=["td", "th"])
    except Exception:
        return _fallback_html_table(block)

    converted = _unescape_markdown_image_syntax(converted.strip())
    if not converted or not _MARKDOWN_TABLE_SEPARATOR_RE.search(converted):
        return _fallback_html_table(block)
    return converted


def normalize_html_tables(markdown: str) -> str:
    """Convert embedded HTML tables to chunker-friendly Markdown or HTML."""

    if "<table" not in markdown.lower():
        return markdown

    locations = list(_HTML_TABLE_BLOCK_RE.finditer(markdown))
    if not locations:
        return markdown

    fences = [match.span() for match in _FENCED_CODE_BLOCK_RE.finditer(markdown)]
    parts: list[str] = []
    last = 0
    for match in locations:
        parts.append(markdown[last : match.start()])
        block = match.group(0)
        if _index_inside_spans(match.start(), fences):
            parts.append(block)
            last = match.end()
            continue

        prefix = "".join(parts).rstrip("\n")
        parts = [prefix, "\n\n", _normalize_one_html_table(block), "\n\n"]
        last = match.end()
        while last < len(markdown) and markdown[last] == "\n":
            last += 1

    parts.append(markdown[last:])
    return "".join(parts)


__all__ = [
    "normalize_html_tables",
    "split_html_table_rows",
    "strip_html_layout_attrs",
]
