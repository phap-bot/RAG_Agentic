"""Source-aware recursive splitter, ported from Go's ``SplitText`` path.

The legacy tier is the mandatory fallback for adaptive strategies. It keeps
protected Markdown regions intact, tracks generated table-header context,
applies semantic overlap, and measures all offsets in Unicode code points.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from rag_agentic.chunking.strategy import SplitterConfig
from rag_agentic.chunking.token_budget import (
    Chunk,
    SplitUnit,
    _rune_split_end,
    token_rune_budget,
)

_ABSOLUTE_MAX_SIZE = 7500
_SEMANTIC_OVERLAP_LOOKBEHIND = 4

_PROTECTED_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\$\$.*?\$\$",
        r"!\[[^\]\n]{0,200}\]\([^\)\n]{1,500}\)",
        r"\[[^\]\n]{1,200}\]\([^\)\n]{1,500}\)",
        r"[ ]*(?:\|[^|\n]*)+\|[\r\n]+\s*(?:\|\s*:?-{3,}:?\s*)+\|[\r\n]+",
        r"[ ]*(?:\|[^|\n]*)+\|[\r\n]+",
        r"```(?:\w+)?[\r\n].*?```",
        r"`[^`\r\n]+`",
    )
)

_TABLE_HEADER_START = re.compile(
    r"^\s*(?:\|[^|\n]*)+[\r\n]+\s*(?:\|\s*:?-{3,}:?\s*)+\|?[\r\n]+$",
    re.I | re.S,
)
_TABLE_ROW = re.compile(r"^\s*(?:\|[^|\n]*)+\|\s*$", re.M)


def protected_spans(text: str) -> list[tuple[int, int]]:
    """Find sorted, non-overlapping protected source ranges."""
    matches = sorted(
        (
            (match.start(), match.end())
            for pattern in _PROTECTED_PATTERNS
            for match in pattern.finditer(text)
            if match.end() > match.start()
        ),
        key=lambda span: (span[0], -span[1]),
    )
    result: list[tuple[int, int]] = []
    last_end = 0
    for start, end in matches:
        if start >= last_end:
            result.append((start, end))
            last_end = end
    return result


def split_by_separators(text: str, separators: Sequence[str], chunk_size: int) -> list[str]:
    """Split recursively by priority separators, retaining each delimiter."""
    if not text or not separators:
        return [text]
    if chunk_size > 0 and len(text) <= chunk_size:
        return [text]
    for index, separator in enumerate(separators):
        if not separator:
            continue
        pieces = re.split(f"({re.escape(separator)})", text)
        pieces = [piece for piece in pieces if piece]
        if len(pieces) <= 1:
            continue
        out: list[str] = []
        remaining = separators[index + 1 :]
        for piece in pieces:
            if chunk_size > 0 and len(piece) > chunk_size and remaining:
                out.extend(split_by_separators(piece, remaining, chunk_size))
            else:
                out.append(piece)
        return out
    return [text]


def build_units_with_protection(
    text: str, spans: Sequence[tuple[int, int]], separators: Sequence[str], chunk_size: int
) -> list[SplitUnit]:
    """Split free text while keeping bounded protected spans atomic."""
    units: list[SplitUnit] = []
    byte_pos = rune_pos = 0
    for start, end in spans:
        if start > byte_pos:
            before = text[byte_pos:start]
            offset = rune_pos
            for part in split_by_separators(before, separators, chunk_size):
                units.append(SplitUnit(part, offset, offset + len(part)))
                offset += len(part)
            rune_pos += len(before)

        protected = text[start:end]
        if len(protected) > _ABSOLUTE_MAX_SIZE:
            offset = 0
            while offset < len(protected):
                split_end = _rune_split_end(protected, offset, _ABSOLUTE_MAX_SIZE)
                units.append(
                    SplitUnit(
                        protected[offset:split_end],
                        rune_pos + offset,
                        rune_pos + split_end,
                    )
                )
                offset = split_end
        else:
            units.append(SplitUnit(protected, rune_pos, rune_pos + len(protected)))
        rune_pos += len(protected)
        byte_pos = end

    if byte_pos < len(text):
        offset = rune_pos
        for part in split_by_separators(text[byte_pos:], separators, chunk_size):
            units.append(SplitUnit(part, offset, offset + len(part)))
            offset += len(part)
    return units


class _TableHeaderTracker:
    priority = 15

    def __init__(self) -> None:
        self.active: dict[int, str] = {}
        self.ended: set[int] = set()
        self.pending_extend: set[int] = set()
        self.pending_table_break = False
        self.header_ended_this_unit = False

    def update(self, text: str) -> None:
        self.header_ended_this_unit = False
        if self.pending_table_break:
            self.pending_table_break = False
            if self.priority in self.active:
                if _first_table_row_column_count(text) > 0:
                    self._clear()
                    self.header_ended_this_unit = True
                else:
                    self._clear()

        if self.priority in self.active and self._header_ends(text):
            self.ended.add(self.priority)
            self.active.pop(self.priority, None)
            self.pending_extend.discard(self.priority)

        if self.priority in self.active and self.priority not in self.pending_extend:
            if _split_ends_with_paragraph_break(text):
                self.pending_table_break = True
            else:
                self._end_on_column_mismatch(text)

        if self.priority in self.pending_extend:
            if _TABLE_ROW.search(text):
                separator = _extract_separator_line(self.active.get(self.priority, ""))
                self.active[self.priority] = text + separator
            self.pending_extend.discard(self.priority)

        if self.priority not in self.active and self.priority not in self.ended:
            match = _TABLE_HEADER_START.fullmatch(text)
            if match:
                header = match.group(0)
                self.active[self.priority] = header
                if _is_empty_table_header_row(header):
                    self.pending_extend.add(self.priority)

        if not self.active:
            self.ended.clear()

    def get_headers(self) -> str:
        return "\n".join(self.active[key] for key in sorted(self.active, reverse=True))

    def _header_ends(self, text: str) -> bool:
        return not text.strip() or next((char for char in text.lstrip() if not char.isspace()), "") != "|"

    def _clear(self) -> None:
        self.ended.add(self.priority)
        self.active.pop(self.priority, None)
        self.pending_extend.discard(self.priority)

    def _end_on_column_mismatch(self, text: str) -> None:
        header = self.active.get(self.priority)
        if header is None:
            return
        row_columns = _first_table_row_column_count(text)
        header_columns = _header_table_column_count(header)
        if row_columns > 0 and header_columns > 0 and row_columns != header_columns:
            self._clear()
            self.header_ended_this_unit = True


def _is_empty_table_header_row(header: str) -> bool:
    first_line = header.split("\n", 1)[0].strip()
    return bool(first_line) and all(char in "| \t" for char in first_line)


def _extract_separator_line(header: str) -> str:
    for line in header.split("\n"):
        if "---" in line:
            return line + "\n"
    return ""


def _split_ends_with_paragraph_break(text: str) -> bool:
    trimmed = text.rstrip(" \t\r")
    return trimmed.endswith("\n\n") or trimmed.endswith("\r\n\r\n")


def _split_table_cells(line: str) -> list[str]:
    parts: list[str] = []
    start = backslashes = 0
    for index, char in enumerate(line):
        if char == "\\":
            backslashes += 1
            continue
        if char == "|" and backslashes % 2 == 0:
            parts.append(line[start:index])
            start = index + 1
        backslashes = 0
    parts.append(line[start:])
    return parts


def _table_row_column_count(line: str) -> int:
    line = line.strip()
    if not line.startswith("|"):
        return 0
    cells = _split_table_cells(line)
    if cells and not cells[0].strip():
        cells = cells[1:]
    if cells and not cells[-1].strip():
        cells = cells[:-1]
    return len(cells)


def _first_table_row_column_count(text: str) -> int:
    for line in text.split("\n"):
        line = line.strip()
        if line and _TABLE_ROW.fullmatch(line):
            return _table_row_column_count(line)
    return 0


def _header_table_column_count(header: str) -> int:
    for line in header.split("\n"):
        line = line.strip()
        if not line or "---" in line:
            continue
        columns = _table_row_column_count(line)
        if columns > 0:
            return columns
    return 0


def _header_column_mismatch(headers: str, next_unit: str) -> bool:
    header_cols = _header_table_column_count(headers)
    row_cols = _first_table_row_column_count(next_unit)
    return header_cols > 0 and row_cols > 0 and header_cols != row_cols


def _units_text(units: Sequence[SplitUnit]) -> str:
    return "".join(unit.text for unit in units)


def _header_column_row(header: str) -> str:
    for line in header.split("\n"):
        line = line.strip()
        if not line or "---" in line:
            continue
        if any(char not in "| \t" for char in line):
            return line
    return ""


def _header_already_present(headers: str, overlap_text: str, unit_text: str) -> bool:
    if headers in overlap_text or headers in unit_text:
        return True
    column_row = _header_column_row(headers)
    return bool(column_row) and (column_row in overlap_text or column_row in unit_text)


def _build_chunk(units: Sequence[SplitUnit], seq: int) -> Chunk:
    return Chunk(
        content=_units_text(units),
        seq=seq,
        start=units[0].start,
        end=units[-1].end,
    )


def _semantic_overlap_window(current: Sequence[SplitUnit], max_length: int) -> list[SplitUnit]:
    if max_length <= 0 or not current:
        return []
    remaining = max_length
    reversed_window: list[SplitUnit] = []
    for unit in reversed(current):
        if remaining <= 0:
            break
        length = len(unit.text)
        if not length:
            continue
        if unit.start == unit.end or unit.end - unit.start != length:
            break
        if length <= remaining:
            reversed_window.append(unit)
            remaining -= length
        else:
            start = length - remaining
            reversed_window.append(
                SplitUnit(unit.text[start:], unit.start + start, unit.end)
            )
            remaining = 0
    return list(reversed(reversed_window))


def _semantic_overlap_boundary(
    text: str, min_end: int = 0
) -> int | None:
    if not text or min_end > len(text):
        return None
    protected = protected_spans(text)

    def valid(start: int, end: int) -> bool:
        if start < 0 or end <= start or end < min_end or end >= len(text):
            return False
        if any(begin <= start < finish for begin, finish in protected):
            return False
        return bool(text[end:].strip())

    best: tuple[int, int, int] | None = None  # priority, start, end

    def consider(start: int, end: int, priority: int) -> None:
        nonlocal best
        if not valid(start, end):
            return
        candidate = (priority, start, end)
        if best is None or candidate[:2] < best[:2]:
            best = candidate

    paragraph_runes = [False] * len(text)
    index = 0
    while index < len(text):
        if text.startswith("\r\n\r\n", index):
            consider(index, index + 4, 1)
            paragraph_runes[index : index + 4] = [True] * 4
            index += 4
        elif text.startswith("\n\n", index):
            consider(index, index + 2, 1)
            paragraph_runes[index : index + 2] = [True] * 2
            index += 2
        else:
            index += 1

    index = 0
    while index < len(text):
        if paragraph_runes[index]:
            index += 1
            continue
        if text.startswith("\r\n", index) and not paragraph_runes[index + 1]:
            consider(index, index + 2, 2)
            index += 2
        elif text[index] == "\n":
            consider(index, index + 1, 2)
            index += 1
        else:
            index += 1

    for index, char in enumerate(text):
        if char in "。？！":
            consider(index, index + 1, 3)
        elif char in ".?!" and index + 1 < len(text) and text[index + 1] == " ":
            consider(index, index + 2, 3)
    return best[2] if best else None


def _trim_units_prefix(units: Sequence[SplitUnit], prefix_length: int) -> list[SplitUnit]:
    remaining = max(0, prefix_length)
    result: list[SplitUnit] = []
    for original in units:
        unit = original
        length = len(unit.text)
        if remaining >= length:
            remaining -= length
            continue
        if remaining:
            unit = SplitUnit(unit.text[remaining:], unit.start + remaining, unit.end)
            remaining = 0
        result.append(unit)
    return result


def _compute_overlap(
    current: Sequence[SplitUnit], chunk_overlap: int, chunk_size: int, next_length: int
) -> tuple[list[SplitUnit], int]:
    if chunk_overlap <= 0:
        return [], 0
    max_overlap = min(chunk_overlap, chunk_size - next_length)
    if max_overlap <= 0:
        return [], 0
    window = _semantic_overlap_window(
        current, max_overlap + _SEMANTIC_OVERLAP_LOOKBEHIND
    )
    if not window:
        return [], 0
    window_text = _units_text(window)
    min_end = max(0, len(window_text) - max_overlap)
    boundary = _semantic_overlap_boundary(window_text, min_end)
    if boundary is None:
        return [], 0
    overlap = _trim_units_prefix(window, boundary)
    overlap_length = sum(len(unit.text) for unit in overlap)
    if not overlap_length or overlap_length > max_overlap or not _units_text(overlap).strip():
        return [], 0
    return overlap, overlap_length


def merge_units(units: Sequence[SplitUnit], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """Merge units into source-addressable chunks with table context/overlap."""
    if not units:
        return []
    tracker = _TableHeaderTracker()
    chunks: list[Chunk] = []
    current: list[SplitUnit] = []
    current_length = 0

    for unit in units:
        unit_length = len(unit.text)
        if unit_length > _ABSOLUTE_MAX_SIZE:
            if current:
                chunks.append(_build_chunk(current, len(chunks)))
                current, current_length = [], 0
            tracker.update(unit.text)
            offset = 0
            while offset < unit_length:
                end = _rune_split_end(unit.text, offset, _ABSOLUTE_MAX_SIZE)
                chunks.append(
                    Chunk(unit.text[offset:end], seq=len(chunks), start=unit.start + offset, end=unit.start + end)
                )
                offset = end
            continue

        tracker.update(unit.text)
        if tracker.header_ended_this_unit and current:
            chunks.append(_build_chunk(current, len(chunks)))
            current, current_length = [], 0
        headers = tracker.get_headers()
        headers_length = len(headers)
        if headers_length > chunk_size:
            headers, headers_length = "", 0

        if current_length + unit_length + headers_length > chunk_size and current:
            chunks.append(_build_chunk(current, len(chunks)))
            current, current_length = _compute_overlap(
                current, chunk_overlap, chunk_size, unit_length
            )
            if headers and headers_length + unit_length <= chunk_size:
                while current and current_length + unit_length + headers_length > chunk_size:
                    current_length -= len(current[0].text)
                    current = current[1:]
                overlap_text = _units_text(current)
                if not _header_already_present(headers, overlap_text, unit.text) and not _header_column_mismatch(headers, unit.text):
                    start = current[0].start if current else unit.start
                    header_unit = SplitUnit(headers, start, start)
                    current = [header_unit, *current]
                    current_length += headers_length

        if current_length + unit_length > _ABSOLUTE_MAX_SIZE and current:
            chunks.append(_build_chunk(current, len(chunks)))
            current, current_length = [], 0
        current.append(unit)
        current_length += unit_length

    if current:
        chunks.append(_build_chunk(current, len(chunks)))
    return chunks


def split_text(text: str, config: SplitterConfig) -> list[Chunk]:
    """Run the Go-compatible legacy splitter with token limits and offsets."""
    if not text:
        return []
    chunk_size = config.chunk_size if config.chunk_size > 0 else 512
    chunk_overlap = max(0, config.chunk_overlap)
    budget = token_rune_budget(config)
    if 0 < budget < chunk_size:
        chunk_size = budget
    units = build_units_with_protection(
        text, protected_spans(text), config.separators, chunk_size
    )
    if budget > 0:
        # The helper is imported lazily to keep chunking modules acyclic.
        from rag_agentic.chunking.token_budget import split_oversize_units

        units = split_oversize_units(units, budget)
    return merge_units(units, chunk_size, chunk_overlap)


__all__ = [
    "build_units_with_protection",
    "merge_units",
    "protected_spans",
    "split_by_separators",
    "split_text",
]
