"""Text-aware chunk merging shared by retrieval, ingestion, and graph flows.

This module ports ``internal/searchutil/chunkmerge.go``. Overlap decisions use
Unicode code points rather than parser offsets when those offsets may not
represent edited text, synthetic table headers, or escaped entities.
Tencent/WeKnora attribution and license terms are retained in the repository
LICENSE.
"""

from __future__ import annotations

import regex
from typing import Protocol, Sequence


_MIN_OVERLAP_RUNES = 12
_DEFAULT_SEARCH_SPAN = 400
_SNIPPET_REGEX_TIMEOUT_SECONDS = 0.25


def extract_snippet(content: str, query: str) -> str:
    """Return a bounded Unicode snippet around the first case-insensitive hit.

    This follows Go ``searchutil.ExtractSnippet``: ``query`` is a regular
    expression, invalid expressions and empty inputs produce an empty result,
    and context is measured in Unicode code points. The timeout bounds work on
    user-supplied expressions while keeping the search utility responsive.
    """
    if not content or not query:
        return ""
    try:
        match = regex.search(
            "(?i)" + query,
            content,
            timeout=_SNIPPET_REGEX_TIMEOUT_SECONDS,
        )
    except (regex.error, TimeoutError):
        return ""
    if match is None:
        return ""

    start = max(0, match.start() - 60)
    end = min(len(content), match.end() + 60)
    snippet = content[start:end]
    if match.end() - match.start() > 100:
        snippet = content[start : match.start() + 100] + "..." + content[match.end() : end]
    snippet = snippet.replace("\n", " ")
    while "  " in snippet:
        snippet = snippet.replace("  ", " ")
    return f"... {snippet.strip()} ..."


def strip_markdown_images(markdown: str) -> str:
    """Remove complete Markdown image constructs while preserving nearby prose.

    Destinations may contain balanced parentheses, angle brackets, escapes,
    and quoted titles. This mirrors Go ``docparser.StripMarkdownImages`` and
    is used before deciding whether a chunk has text for LLM enrichment.
    """
    spans: list[tuple[int, int]] = []
    cursor = 0
    while cursor + 1 < len(markdown):
        marker = markdown.find("![", cursor)
        if marker < 0:
            break
        if _is_escaped(markdown, marker):
            cursor = marker + 2
            continue

        alt_end = _find_image_alt_end(markdown, marker + 2)
        if alt_end < 0:
            cursor = marker + 2
            continue
        target_end = _find_image_target_end(markdown, alt_end + 2)
        if target_end is None:
            cursor = alt_end + 1
            continue
        spans.append((marker, target_end + 1))
        cursor = target_end + 1

    if not spans:
        return markdown
    output: list[str] = []
    previous = 0
    for start, end in spans:
        output.append(markdown[previous:start])
        previous = end
    output.append(markdown[previous:])
    return "".join(output)


def _find_image_alt_end(markdown: str, start: int) -> int:
    for index in range(start, len(markdown) - 1):
        if markdown[index] == "]" and markdown[index + 1] == "(" and not _is_escaped(markdown, index):
            return index
    return -1


def _find_image_target_end(markdown: str, start: int) -> int | None:
    depth = 1
    in_angle_destination = False
    seen_nonspace = False
    quote: str | None = None
    index = start
    while index < len(markdown):
        character = markdown[index]
        if character == "\\":
            index += 2
            continue

        if not seen_nonspace and not _is_markdown_space(character):
            seen_nonspace = True
            if character == "<":
                in_angle_destination = True
                index += 1
                continue

        if in_angle_destination:
            if character == ">":
                in_angle_destination = False
            index += 1
            continue

        if quote is not None:
            if character == quote:
                quote = None
            index += 1
            continue

        if character in {'"', "'"} and index > start and _is_markdown_space(markdown[index - 1]):
            quote = character
            index += 1
            continue

        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _is_markdown_space(character: str) -> bool:
    return character in {" ", "\t", "\n", "\r"}


def _is_escaped(value: str, position: int) -> bool:
    backslashes = 0
    index = position - 1
    while index >= 0 and value[index] == "\\":
        backslashes += 1
        index -= 1
    return backslashes % 2 == 1


class TextChunk(Protocol):
    """Minimum chunk shape needed to reconstruct an ordered text body."""

    content: str
    start_at: int
    end_at: int
    chunk_index: int


def join_chunk_content(acc: str, next_content: str, separator: str) -> str:
    """Join current chunk bodies, removing only safe containment or overlap."""
    if not acc:
        return next_content
    if not next_content:
        return acc
    if contains_chunk_content(acc, next_content):
        return acc
    if contains_chunk_content(next_content, acc):
        return next_content

    acc_window = acc[-_DEFAULT_SEARCH_SPAN :]
    next_window = next_content[:_DEFAULT_SEARCH_SPAN]
    max_overlap = min(len(acc_window), len(next_window))
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        if acc_window[-overlap:] == next_window[:overlap]:
            return acc + next_content[overlap:]
    return acc + separator + next_content


def contains_chunk_content(container: str, contained: str) -> bool:
    """Return whether a full body is safely represented by another body."""
    if not container or not contained:
        return False
    if container == contained:
        return True
    return len(contained) >= _MIN_OVERLAP_RUNES and contained in container


def append_with_overlap(acc: str, next_content: str, position_overlap: int) -> str:
    """Append chunks after finding a textual suffix/prefix overlap.

    The position estimate bounds the search; text matching determines the
    actual trim. With no positive positional overlap, concatenate verbatim to
    avoid deleting repeated real content from adjacent chunks.
    """
    if not acc:
        return next_content
    if not next_content:
        return acc
    if position_overlap <= 0:
        return acc + next_content

    max_overlap = min(len(acc), len(next_content))
    max_overlap = min(max_overlap, max(position_overlap * 3, _DEFAULT_SEARCH_SPAN))
    head_slack = max(position_overlap * 2, 320)
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        needle = acc[-overlap:]
        position = next_content.find(
            needle, 0, min(len(next_content), head_slack + len(needle))
        )
        if 0 <= position <= head_slack:
            return acc + next_content[position + overlap :]
    return acc + next_content


def append_with_exact_overlap(
    acc: str, next_content: str, overlap: int
) -> tuple[str, bool]:
    """Trim a caller-verified positional overlap, returning ``(text, ok)``."""
    if not acc:
        return next_content, True
    if not next_content:
        return acc, True
    if overlap < 0:
        return "", False
    if overlap == 0:
        return acc + next_content, True
    if overlap > len(acc) or overlap > len(next_content):
        return "", False
    if acc[-overlap:] != next_content[:overlap]:
        return "", False
    return acc + next_content[overlap:], True


def merge_text_chunks(chunks: Sequence[TextChunk | None], gap_separator: str) -> str:
    """Sort chunks by source position and reconstruct their text bodies.

    Chunks with missing end offsets are treated as independent paragraphs.
    ``None`` entries are ignored; non-text filtering remains the caller's job.
    """
    ordered = sorted(
        (chunk for chunk in chunks if chunk is not None),
        key=lambda chunk: (chunk.start_at, chunk.chunk_index),
    )
    merged = ""
    merged_end = -1

    for chunk in ordered:
        if not chunk.content:
            continue
        if not merged:
            merged = chunk.content
            if chunk.end_at > 0:
                merged_end = chunk.end_at
            continue

        if chunk.start_at > merged_end or chunk.end_at == 0:
            merged += gap_separator + chunk.content
            if chunk.end_at > 0:
                merged_end = chunk.end_at
            continue

        if chunk.end_at > merged_end:
            overlap = merged_end - chunk.start_at
            if len(chunk.content) == chunk.end_at - chunk.start_at:
                exact, ok = append_with_exact_overlap(merged, chunk.content, overlap)
                if ok:
                    merged = exact
                else:
                    merged = append_with_overlap(merged, chunk.content, overlap)
            else:
                merged = append_with_overlap(merged, chunk.content, overlap)
            merged_end = chunk.end_at

    return merged


__all__ = [
    "TextChunk",
    "append_with_exact_overlap",
    "append_with_overlap",
    "contains_chunk_content",
    "join_chunk_content",
    "merge_text_chunks",
]
