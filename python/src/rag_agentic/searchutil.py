"""Text-aware chunk merging shared by retrieval, ingestion, and graph flows.

This module ports ``internal/searchutil/chunkmerge.go``. Overlap decisions use
Unicode code points rather than parser offsets when those offsets may not
represent edited text, synthetic table headers, or escaped entities.
Tencent/WeKnora attribution and license terms are retained in the repository
LICENSE.
"""

from __future__ import annotations

from typing import Protocol, Sequence


_MIN_OVERLAP_RUNES = 12
_DEFAULT_SEARCH_SPAN = 400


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
