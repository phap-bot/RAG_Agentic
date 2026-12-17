"""Normalize parser-emitted HTML tables before document chunking.

Behavior follows Tencent/WeKnora's ``docparser.NormalizeHTMLTables``. Tables
that cannot be represented safely in GFM retain their structure and are made
row-splittable. Upstream attribution and terms are in the repository LICENSE.
"""

from __future__ import annotations

from html.parser import HTMLParser
import re

from markdownify import markdownify

_HTML_TABLE = re.compile(r"(?is)<table\b[^>]*>.*?</table>")
_FENCED_CODE = re.compile(r"(?s)(?:```|~~~)[^\n]*\n.*?(?:```|~~~)")
_SPAN_ATTR = re.compile(r"(?i)\b(?:row|col)span\s*=\s*[\"']?(?:[2-9]|\d{2,})")
_TABLE_ROW = re.compile(r"(?i)<tr\b")
_GFM_SEPARATOR = re.compile(r"(?m)^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$")
_IMAGE_TAG = re.compile(r"(?is)<img\b[^>]*>")
_IMAGE_SYNTAX = re.compile(r"!\\\[([^\]]*)\\\]\(([^)]*)\)")
_LAYOUT_ATTRS = frozenset(
    {"style", "class", "align", "valign", "width", "height", "bgcolor"}
)


class _ImageAttributes(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.attributes: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.casefold() == "img":
            self.attributes = {
                name.casefold(): value or "" for name, value in attrs
            }

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)


def normalize_html_tables(markdown: str) -> str:
    """Convert inline HTML tables to GFM or preserve split-friendly HTML."""
    if "<table" not in markdown.casefold():
        return markdown
    matches = list(_HTML_TABLE.finditer(markdown))
    if not matches:
        return markdown

    fences = [(match.start(), match.end()) for match in _FENCED_CODE.finditer(markdown)]
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        block = match.group(0)
        pieces.append(markdown[cursor : match.start()])
        if any(start <= match.start() < end for start, end in fences):
            pieces.append(block)
            cursor = match.end()
            continue

        prefix = "".join(pieces).rstrip("\n")
        pieces = [prefix, "\n\n", _normalize_one_table(block), "\n\n"]
        cursor = match.end()
        while cursor < len(markdown) and markdown[cursor] == "\n":
            cursor += 1
    pieces.append(markdown[cursor:])
    return "".join(pieces)


def _normalize_one_table(block: str) -> str:
    def fallback() -> str:
        return _split_table_rows(_strip_layout_attributes(block))

    if _SPAN_ATTR.search(block) or re.search(r"(?i)<br\b|<(?:ul|ol)\b", block):
        return fallback()

    images: dict[str, str] = {}

    def hold_image(match: re.Match[str]) -> str:
        parser = _ImageAttributes()
        try:
            parser.feed(match.group(0))
            parser.close()
        except Exception:
            return match.group(0)
        source = parser.attributes.get("src", "")
        if not source:
            return match.group(0)
        marker = f"RAGIMAGEPLACEHOLDER{len(images)}END"
        alt = parser.attributes.get("alt", "")
        images[marker] = f"![{alt}]({source})"
        return marker

    source = _IMAGE_TAG.sub(hold_image, block)
    try:
        converted = markdownify(source).strip()
    except Exception:
        return fallback()
    if not converted or not _GFM_SEPARATOR.search(converted):
        return fallback()
    converted = _IMAGE_SYNTAX.sub(r"![\1](\2)", converted)
    for marker, image_markdown in images.items():
        converted = converted.replace(marker, image_markdown)
    return converted


def _strip_layout_attributes(fragment: str) -> str:
    """Remove only presentational attrs from HTML start tags, preserving text."""
    output: list[str] = []
    cursor = 0
    while cursor < len(fragment):
        start = fragment.find("<", cursor)
        if start < 0:
            output.append(fragment[cursor:])
            break
        output.append(fragment[cursor:start])
        if fragment.startswith("<!--", start):
            end = fragment.find("-->", start + 4)
            if end < 0:
                output.append(fragment[start:])
                break
            end += 3
            output.append(fragment[start:end])
            cursor = end
            continue
        end = _tag_end(fragment, start)
        if end < 0:
            output.append(fragment[start:])
            break
        tag = fragment[start : end + 1]
        output.append(_strip_start_tag_attrs(tag))
        cursor = end + 1
    return "".join(output)


def _tag_end(value: str, start: int) -> int:
    quote = ""
    for index in range(start + 1, len(value)):
        char = value[index]
        if quote:
            if char == quote:
                quote = ""
        elif char in "\"'":
            quote = char
        elif char == ">":
            return index
    return -1


def _strip_start_tag_attrs(tag: str) -> str:
    if not tag.startswith("<") or tag.startswith(("</", "<!", "<?")):
        return tag
    end = len(tag) - 1
    inner_end = end - 1 if end > 0 and tag[end - 1] == "/" else end
    name_end = 1
    while name_end < inner_end and not tag[name_end].isspace() and tag[name_end] not in "/>":
        name_end += 1
    if name_end == inner_end:
        return tag

    kept = [tag[:name_end]]
    cursor = name_end
    while cursor < inner_end:
        whitespace_start = cursor
        while cursor < inner_end and tag[cursor].isspace():
            cursor += 1
        if cursor >= inner_end:
            kept.append(tag[whitespace_start:inner_end])
            break
        attr_start = cursor
        while cursor < inner_end and not tag[cursor].isspace() and tag[cursor] not in "=/>":
            cursor += 1
        if cursor == attr_start:
            kept.append(tag[whitespace_start : cursor + 1])
            cursor += 1
            continue
        attr_name = tag[attr_start:cursor].casefold()
        while cursor < inner_end and tag[cursor].isspace():
            cursor += 1
        if cursor < inner_end and tag[cursor] == "=":
            cursor += 1
            while cursor < inner_end and tag[cursor].isspace():
                cursor += 1
            if cursor < inner_end and tag[cursor] in "\"'":
                quote = tag[cursor]
                cursor += 1
                while cursor < inner_end and tag[cursor] != quote:
                    cursor += 1
                if cursor < inner_end:
                    cursor += 1
            else:
                while cursor < inner_end and not tag[cursor].isspace() and tag[cursor] != ">":
                    cursor += 1
        if attr_name not in _LAYOUT_ATTRS:
            kept.append(tag[whitespace_start:cursor])
    kept.append(tag[inner_end:])
    return "".join(kept)


def _split_table_rows(block: str) -> str:
    rows = list(_TABLE_ROW.finditer(block))
    if not rows:
        return block.strip()
    pieces: list[str] = []
    cursor = 0
    for row in rows:
        pieces.append(block[cursor : row.start()])
        if row.start() == 0 or block[row.start() - 1] != "\n":
            pieces.append("\n")
        pieces.append(row.group(0))
        cursor = row.end()
    pieces.append(block[cursor:])
    return "".join(pieces).strip()


__all__ = ["normalize_html_tables"]
