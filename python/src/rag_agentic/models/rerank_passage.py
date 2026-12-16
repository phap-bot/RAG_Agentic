"""Passage text preparation for relevance models.

Ported from ``internal/reranking/passage.go`` in Tencent/WeKnora. Prose loses
formatting noise while fenced code stays intact so URLs, markup, operators,
and XML that carry evidence are not rewritten as prose.
"""

from __future__ import annotations

import re


_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)")
_LINKED_IMAGE = re.compile(
    r"\[!\[([^\]]*)\]\(([^()\s]*(?:\([^)]*\)[^()\s]*)*)\)\]"
    r"\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)"
)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\([^()\s]*(?:\([^)]*\)[^()\s]*)*\)")
_RAW_URL = re.compile(r"https?://[^\s)\]>]+")
_LATEX_BLOCK = re.compile(r"\$\$(.*?)\$\$", re.DOTALL)
_TABLE_SEPARATOR = re.compile(r"(?m)^[ \t]*\|[ \t:|-]+\|[ \t]*$")
_TABLE_ROW = re.compile(r"(?m)^[ \t]*\|(.+?)\|[ \t]*$")
_HEADING_PREFIX = re.compile(r"(?m)^#{1,6}\s+")
_BLOCKQUOTE = re.compile(r"(?m)^>\s?")
_BOLD_ITALIC_3 = re.compile(r"\*{3}(.+?)\*{3}")
_BOLD_ITALIC_2 = re.compile(r"\*{2}(.+?)\*{2}")
_BOLD_ITALIC_1 = re.compile(r"\*(.+?)\*")
_EXCESSIVE_NEWLINES = re.compile(r"\n{3,}")
_LIST_MARKER = re.compile(r"(?m)^[\t ]*(?:[-*+]|\d+\.)\s+")
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")


def _passage_fence(line: str) -> tuple[str, int, str]:
    """Recognize a top-level CommonMark fence with up to three leading spaces."""
    trimmed = line.lstrip(" ")
    if len(line) - len(trimmed) > 3 or not trimmed:
        return "", 0, ""
    marker = trimmed[0]
    if marker not in ("`", "~"):
        return "", 0, ""
    length = 0
    while length < len(trimmed) and trimmed[length] == marker:
        length += 1
    return marker, length, trimmed[length:]


def clean_passage(text: str) -> str:
    """Strip prose markup while unwrapping and preserving fenced code blocks."""
    output: list[str] = []
    prose: list[str] = []
    fence_char = ""
    fence_length = 0

    def flush_prose() -> None:
        if prose:
            output.append(_clean_passage_prose("".join(prose)))
            prose.clear()

    # Split only at LF, matching Go's strings.SplitAfterSeq(text, "\n").
    pieces = text.split("\n")
    for index, piece in enumerate(pieces):
        line = piece + ("\n" if index < len(pieces) - 1 else "")
        marker, length, tail = _passage_fence(line)
        if not fence_char:
            if length < 3 or (marker == "`" and "`" in tail):
                prose.append(line)
                continue
            flush_prose()
            fence_char, fence_length = marker, length
        elif (
            marker == fence_char
            and length >= fence_length
            and not tail.strip(" \t\r\n")
        ):
            fence_char, fence_length = "", 0
        else:
            output.append(line)

    flush_prose()
    return "".join(output).strip()


def _clean_passage_prose(text: str) -> str:
    text = _LATEX_BLOCK.sub(r"\1", text)
    text = _HTML_TAG.sub("", text)
    text = _LINKED_IMAGE.sub(r"![\1](\2)", text)
    text = _MARKDOWN_IMAGE.sub("", text)
    text = _MARKDOWN_LINK.sub(r"\1", text)
    text = _RAW_URL.sub("", text)
    text = _TABLE_SEPARATOR.sub("", text)

    def format_table_row(match: re.Match[str]) -> str:
        cells = (cell.strip() for cell in match.group(1).split("|"))
        return ", ".join(cell for cell in cells if cell)

    text = _TABLE_ROW.sub(format_table_row, text)
    text = _HEADING_PREFIX.sub("", text)
    text = _BLOCKQUOTE.sub("", text)
    text = _BOLD_ITALIC_3.sub(r"\1", text)
    text = _BOLD_ITALIC_2.sub(r"\1", text)
    text = _BOLD_ITALIC_1.sub(r"\1", text)
    text = _LIST_MARKER.sub("", text)
    return _EXCESSIVE_NEWLINES.sub("\n\n", text)


__all__ = ["clean_passage"]
