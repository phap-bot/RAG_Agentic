"""Boundary-driven chunking for structured plain text and PDF extraction."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import re
from collections.abc import Sequence

from rag_agentic.chunking.legacy_splitter import protected_spans, split_text
from rag_agentic.chunking.strategy import (
    LANG_CHINESE,
    LANG_ENGLISH,
    LANG_GERMAN,
    SplitterConfig,
    _ALL_CAPS_HEADING,
    _CHINESE_CHAPTER,
    _ENGLISH_CHAPTER,
    _GERMAN_CHAPTER,
    _NUMBERED_SECTION,
    _PAGE_FOOTER,
    _VISUAL_SEPARATOR,
)
from rag_agentic.chunking.token_budget import Chunk

_PRIO_FORM_FEED = 100
_PRIO_NUMBERED_HEAD = 90
_PRIO_CHAPTER_MARKER = 85
_PRIO_ALL_CAPS_HEADING = 70
_PRIO_VISUAL_SEPARATOR = 60
_PRIO_PAGE_FOOTER = 50
_PRIO_BLANK_BLOCK = 40
_EXCESSIVE_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Boundary:
    rune_start: int
    priority: int


def find_heuristic_boundaries(text: str, languages: Sequence[str] = ()) -> list[Boundary]:
    """Find ordered structure boundaries; retain the strongest at each offset."""
    boundaries = [Boundary(index, _PRIO_FORM_FEED) for index, char in enumerate(text) if char == "\f"]
    chapter_patterns = _chapter_patterns(languages)
    position = 0
    in_fence = False
    lines = text.split("\n")
    for index, line in enumerate(lines):
        trimmed = line.strip()
        if trimmed.startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            priority = _line_boundary_priority(line, chapter_patterns)
            if priority:
                boundaries.append(Boundary(position, priority))
        position += len(line) + (index < len(lines) - 1)

    byte_position = rune_position = 0
    for match in _EXCESSIVE_BLANKS.finditer(text):
        rune_position += len(text[byte_position : match.end()])
        byte_position = match.end()
        boundaries.append(Boundary(rune_position, _PRIO_BLANK_BLOCK))

    # Python's stable sort plus explicit priority key matches the Go tie rule.
    boundaries.sort(key=lambda boundary: (boundary.rune_start, -boundary.priority))
    deduplicated: list[Boundary] = []
    previous = -1
    for boundary in boundaries:
        if boundary.rune_start != previous:
            deduplicated.append(boundary)
            previous = boundary.rune_start
    return deduplicated


def _chapter_patterns(languages: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    mapping = {
        LANG_GERMAN: _GERMAN_CHAPTER,
        LANG_ENGLISH: _ENGLISH_CHAPTER,
        LANG_CHINESE: _CHINESE_CHAPTER,
    }
    if not languages:
        return tuple(mapping.values())
    selected = tuple(mapping[language] for language in languages if language in mapping)
    return selected or tuple(mapping.values())


def _line_boundary_priority(
    line: str, chapter_patterns: Sequence[re.Pattern[str]]
) -> int:
    if any(pattern.fullmatch(line) for pattern in chapter_patterns):
        return _PRIO_CHAPTER_MARKER
    for pattern, priority in (
        (_NUMBERED_SECTION, _PRIO_NUMBERED_HEAD),
        (_ALL_CAPS_HEADING, _PRIO_ALL_CAPS_HEADING),
        (_VISUAL_SEPARATOR, _PRIO_VISUAL_SEPARATOR),
        (_PAGE_FOOTER, _PRIO_PAGE_FOOTER),
    ):
        if pattern.fullmatch(line):
            return priority
    return 0


def drop_bounds_inside_spans(
    boundaries: Sequence[Boundary], spans: Sequence[tuple[int, int]]
) -> list[Boundary]:
    """Drop boundaries strictly inside protected ranges; preserve edge cuts."""
    if not spans:
        return list(boundaries)
    kept: list[Boundary] = []
    span_index = 0
    for boundary in boundaries:
        position = boundary.rune_start
        while span_index < len(spans) and spans[span_index][1] <= position:
            span_index += 1
        if span_index < len(spans):
            start, end = spans[span_index]
            if start < position < end:
                continue
        kept.append(boundary)
    return kept


def split_by_heuristics(text: str, config: SplitterConfig) -> list[Chunk]:
    """Greedily pack structural blocks and delegate oversized blocks to legacy."""
    if not text:
        return []
    runes = list(text)
    total_runes = len(runes)
    if total_runes <= config.chunk_size:
        return split_text(text, config)

    boundaries = find_heuristic_boundaries(text, config.languages)
    boundaries = drop_bounds_inside_spans(boundaries, protected_spans(text))
    if not boundaries:
        return split_text(text, config)
    boundaries.append(Boundary(total_runes, 0))
    if boundaries[0].rune_start != 0:
        boundaries.insert(0, Boundary(0, 0))

    chunks: list[Chunk] = []
    chunk_start = current_end = boundaries[0].rune_start
    minimum_chunk_size = max(config.chunk_size // 4, 50)
    for boundary in boundaries[1:]:
        next_end = boundary.rune_start
        block_length = next_end - current_end
        if block_length > config.chunk_size:
            if current_end > chunk_start:
                _append_chunk(chunks, runes, chunk_start, current_end)
                chunk_start = current_end
            _append_oversize_block(chunks, runes, current_end, next_end, config)
            current_end = chunk_start = next_end
            continue

        accumulated = next_end - chunk_start
        if accumulated > config.chunk_size and current_end - chunk_start >= minimum_chunk_size:
            _append_chunk(chunks, runes, chunk_start, current_end)
            chunk_start = apply_overlap_aligned(
                runes, current_end, config.chunk_overlap, boundaries
            )
        current_end = next_end

    if current_end > chunk_start:
        _append_chunk(chunks, runes, chunk_start, current_end)
    return [Chunk(c.content, c.context_header, index, c.start, c.end) for index, c in enumerate(chunks)]


def _append_chunk(chunks: list[Chunk], runes: Sequence[str], start: int, end: int) -> None:
    if end <= start:
        return
    content = "".join(runes[start:end])
    if content.strip():
        chunks.append(Chunk(content, seq=len(chunks), start=start, end=end))


def _append_oversize_block(
    chunks: list[Chunk], runes: Sequence[str], start: int, end: int, config: SplitterConfig
) -> None:
    if end <= start:
        return
    subtext = "".join(runes[start:end])
    for subchunk in split_text(subtext, config):
        chunks.append(
            Chunk(
                subchunk.content,
                seq=len(chunks),
                start=start + subchunk.start,
                end=start + subchunk.end,
            )
        )


def apply_overlap_aligned(
    runes: Sequence[str], current_end: int, overlap: int, boundaries: Sequence[Boundary]
) -> int:
    """Choose a nearby preceding structural or newline boundary for overlap."""
    if overlap <= 0:
        return current_end
    target = max(current_end - overlap, 0)
    window_start = max(current_end - 2 * overlap, 0)
    boundary_index = bisect_left(boundaries, current_end, key=lambda item: item.rune_start) - 1
    if boundary_index >= 0 and boundaries[boundary_index].rune_start >= window_start:
        return boundaries[boundary_index].rune_start
    for index in range(target, window_start, -1):
        if index < len(runes) and runes[index] == "\n":
            return index + 1
    return target


__all__ = [
    "Boundary",
    "apply_overlap_aligned",
    "drop_bounds_inside_spans",
    "find_heuristic_boundaries",
    "split_by_heuristics",
]
