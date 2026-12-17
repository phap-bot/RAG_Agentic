"""Markdown heading aware chunking with source-backed breadcrumbs."""

from __future__ import annotations

from dataclasses import dataclass
import re
from collections.abc import Sequence

from rag_agentic.chunking.legacy_splitter import split_text
from rag_agentic.chunking.strategy import DocProfile, SplitterConfig, profile_document
from rag_agentic.chunking.token_budget import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:[ \t]+#+)?\s*$")


class HeadingHierarchy:
    """Track active Markdown heading ancestry by level."""

    def __init__(self) -> None:
        self._stack = [""] * 6
        self.depth = 0

    def observe(self, line: str) -> tuple[int, str]:
        match = _HEADING.fullmatch(line)
        if not match:
            return 0, ""
        level = len(match.group(1))
        heading = match.group(2).strip()
        self._stack[level - 1] = heading
        self._stack[level:] = [""] * (6 - level)
        self.depth = max((i + 1 for i, value in enumerate(self._stack) if value), default=0)
        return level, heading

    def breadcrumb(self) -> str:
        return " > ".join(value for value in self._stack[: self.depth] if value)

    def breadcrumb_with_hashes(self) -> str:
        return "\n".join(
            f"{'#' * (i + 1)} {value}"
            for i, value in enumerate(self._stack[: self.depth])
            if value
        )

    def copy(self) -> HeadingHierarchy:
        clone = HeadingHierarchy()
        clone._stack = self._stack.copy()
        clone.depth = self.depth
        return clone

    def reset(self) -> None:
        self._stack = [""] * 6
        self.depth = 0


class _MarkdownFence:
    def __init__(self) -> None:
        self.marker = ""
        self.length = 0

    def consume(self, raw_line: str) -> bool:
        inside = self.length > 0
        line = raw_line.removesuffix("\r")
        indent = len(line) - len(line.lstrip(" "))
        if indent > 3 or indent == len(line):
            return inside
        line = line[indent:]
        marker = line[0]
        if marker not in "`~":
            return inside
        length = len(line) - len(line.lstrip(marker))
        if length < 3:
            return inside
        rest = line[length:]
        if inside:
            if marker == self.marker and length >= self.length and not rest.strip(" \t"):
                self.marker, self.length = "", 0
            return True
        if marker == "`" and "`" in rest:
            return False
        self.marker, self.length = marker, length
        return True


@dataclass(frozen=True)
class _Boundary:
    rune_start: int
    line: str = ""


@dataclass(frozen=True)
class _SectionBreadcrumb:
    rune_start: int
    breadcrumb: str


def split_by_headings(text: str, config: SplitterConfig, profile: DocProfile | None = None) -> list[Chunk]:
    """Split at dominant-level headings, preserving source offsets."""
    if not text:
        return []
    profile = profile or profile_document(text)
    primary_level = profile.dominant_heading_level()
    if not primary_level:
        return split_text(text, config)
    bounds = _find_heading_boundaries(text, primary_level)
    if len(bounds) <= 1:
        return split_text(text, config)

    runes = list(text)
    hierarchy = HeadingHierarchy()
    chunks: list[Chunk] = []
    for index, boundary in enumerate(bounds):
        end = bounds[index + 1].rune_start if index + 1 < len(bounds) else len(runes)
        if boundary.line:
            hierarchy.observe(boundary.line)
        breadcrumb = hierarchy.breadcrumb_with_hashes()
        section_seed = hierarchy.copy()
        section_runes = runes[boundary.rune_start:end]
        _observe_subheadings(section_runes, primary_level, hierarchy)
        if not section_runes:
            continue
        section_text = "".join(section_runes)
        section_length = len(section_runes)
        if len(breadcrumb) + 2 + section_length <= config.chunk_size:
            chunks.append(Chunk(section_text, breadcrumb, len(chunks), boundary.rune_start, end))
            continue

        breadcrumbs = _section_breadcrumbs(section_runes, primary_level, section_seed)
        for subchunk in split_text(section_text, config):
            chunks.append(
                Chunk(
                    subchunk.content,
                    _breadcrumb_at_offset(breadcrumbs, subchunk.start, breadcrumb),
                    len(chunks),
                    boundary.rune_start + subchunk.start,
                    boundary.rune_start + subchunk.end,
                )
            )
    return coalesce_tiny_chunks(chunks, config.chunk_size)


def _find_heading_boundaries(text: str, primary_level: int) -> list[_Boundary]:
    bounds = [_Boundary(0)]
    position = 0
    fence = _MarkdownFence()
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if not fence.consume(line):
            match = _HEADING.fullmatch(line)
            if match and len(match.group(1)) <= primary_level:
                if position > 0:
                    bounds.append(_Boundary(position, line))
                else:
                    bounds[0] = _Boundary(0, line)
        position += len(line)
        if index < len(lines) - 1:
            position += 1
    return bounds


def _observe_subheadings(runes: Sequence[str], primary_level: int, hierarchy: HeadingHierarchy) -> None:
    fence = _MarkdownFence()
    for line in "".join(runes).split("\n"):
        if fence.consume(line):
            continue
        match = _HEADING.fullmatch(line)
        if match and len(match.group(1)) > primary_level:
            hierarchy.observe(line)


def _section_breadcrumbs(
    runes: Sequence[str], primary_level: int, seed: HeadingHierarchy
) -> list[_SectionBreadcrumb]:
    hierarchy = seed.copy()
    result = [_SectionBreadcrumb(0, hierarchy.breadcrumb_with_hashes())]
    position = 0
    fence = _MarkdownFence()
    lines = "".join(runes).split("\n")
    for index, line in enumerate(lines):
        if not fence.consume(line):
            match = _HEADING.fullmatch(line)
            if match and len(match.group(1)) > primary_level:
                hierarchy.observe(line)
                result.append(_SectionBreadcrumb(position, hierarchy.breadcrumb_with_hashes()))
        position += len(line) + (index < len(lines) - 1)
    return result


def _breadcrumb_at_offset(
    breadcrumbs: Sequence[_SectionBreadcrumb], offset: int, fallback: str
) -> str:
    result = fallback
    for entry in breadcrumbs:
        if entry.rune_start > offset:
            break
        result = entry.breadcrumb
    return result


def common_heading_prefix(first: str, second: str) -> str:
    if first == second:
        return first
    left, right = first.split("\n"), second.split("\n")
    common: list[str] = []
    for a, b in zip(left, right):
        if a != b:
            break
        common.append(a)
    return "\n".join(common)


def coalesce_tiny_chunks(chunks: Sequence[Chunk], chunk_size: int) -> list[Chunk]:
    if len(chunks) <= 1 or chunk_size <= 0:
        return list(chunks)
    target = max(chunk_size // 2, 200)
    output: list[Chunk] = []
    current = chunks[0]
    current_length = len(current.content)
    for following in chunks[1:]:
        next_length = len(following.content)
        shared = common_heading_prefix(current.context_header, following.context_header)
        if (
            shared
            and current.end == following.start
            and current_length < target
            and current_length + next_length <= chunk_size
        ):
            current = Chunk(
                current.content + following.content,
                shared,
                current.seq,
                current.start,
                following.end,
            )
            current_length += next_length
            continue
        output.append(current)
        current = following
        current_length = next_length
    output.append(current)
    return [Chunk(c.content, c.context_header, i, c.start, c.end) for i, c in enumerate(output)]


__all__ = [
    "HeadingHierarchy",
    "coalesce_tiny_chunks",
    "common_heading_prefix",
    "split_by_headings",
]
