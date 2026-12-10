"""Normalize OCR/layout HTML tables before Markdown chunking.

PaddleOCR-VL and similar engines often emit inline ``<table>`` blocks.  A
valid table is converted to GFM when possible; tables whose row/column spans or
cell markup cannot be represented in Markdown stay HTML, with presentational
attributes removed and rows separated so downstream chunkers can split them.
"""

from __future__ import annotations

from html import escape, unescape
import re

from markdownify import markdownify


_HTML_TABLE_BLOCK_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_FENCED_CODE_BLOCK_RE = re.compile(
    r"(?:```|~~~)[^\n]*\n.*?(?:```|~~~)", re.DOTALL
)
_HTML_LAYOUT_ATTRS = {"style", "class", "align", "valign", "width", "height", "bgcolor"}
_HTML_START_TAG_RE = re.compile(r"<[A-Za-z][A-Za-z0-9:-]*")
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
    """Remove visual attributes from start tags without changing text values."""

    parts: list[str] = []
    cursor = 0
    while cursor < len(fragment):
        start = fragment.find("<", cursor)
        if start < 0:
            parts.append(fragment[cursor:])
            break
        parts.append(fragment[cursor:start])

        if fragment.startswith("<!--", start):
            end = fragment.find("-->", start + 4)
            if end < 0:
                parts.append(fragment[start:])
                break
            end += 3
            parts.append(fragment[start:end])
            cursor = end
            continue

        match = _HTML_START_TAG_RE.match(fragment, start)
        if match is None:
            parts.append("<")
            cursor = start + 1
            continue

        quote = ""
        end = match.end()
        while end < len(fragment):
            char = fragment[end]
            if quote:
                if char == quote:
                    quote = ""
            elif char in "\"'":
                quote = char
            elif char == ">":
                end += 1
                break
            end += 1

        tag = fragment[start:end]
        parts.append(_strip_layout_attrs_from_start_tag(tag, match.end() - start))
        cursor = end

    return "".join(parts)


def _strip_layout_attrs_from_start_tag(tag: str, attrs_start: int) -> str:
    attributes: list[str] = []
    changed = False
    cursor = attrs_start
    while cursor < len(tag):
        segment_start = cursor
        while cursor < len(tag) and tag[cursor].isspace():
            cursor += 1
        if cursor >= len(tag) or tag[cursor] in "/>" :
            tail = tag[segment_start:]
            break

        name_start = cursor
        while cursor < len(tag) and not tag[cursor].isspace() and tag[cursor] not in "=/>":
            cursor += 1
        if cursor == name_start:
            tail = tag[segment_start:]
            break
        name = tag[name_start:cursor].lower()

        while cursor < len(tag) and tag[cursor].isspace():
            cursor += 1
        value = None
        if cursor < len(tag) and tag[cursor] == "=":
            cursor += 1
            while cursor < len(tag) and tag[cursor].isspace():
                cursor += 1
            if cursor < len(tag) and tag[cursor] in "\"'":
                quote = tag[cursor]
                cursor += 1
                value_start = cursor
                while cursor < len(tag) and tag[cursor] != quote:
                    cursor += 1
                value = tag[value_start:cursor]
                if cursor < len(tag):
                    cursor += 1
            else:
                value_start = cursor
                while cursor < len(tag) and not tag[cursor].isspace() and tag[cursor] != ">":
                    if tag[cursor] == "/" and cursor + 1 < len(tag) and tag[cursor + 1] == ">":
                        break
                    cursor += 1
                value = tag[value_start:cursor]

        if name in _HTML_LAYOUT_ATTRS:
            changed = True
            continue
        leading_space = tag[segment_start:name_start]
        if value is None:
            attributes.append(f"{leading_space}{name}")
        else:
            escaped_value = escape(unescape(value), quote=True)
            attributes.append(f'{leading_space}{name}="{escaped_value}"')
    else:
        tail = ""

    if not changed:
        return tag
    return tag[:attrs_start] + "".join(attributes) + tail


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
