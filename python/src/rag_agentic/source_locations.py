"""Source-position indexing and citation locators for parsed documents.

Behavioral port of Go's ``internal/sourceloc`` assignment, alignment, and
verified block-remapping paths. Markdown positions are Unicode code-point
offsets, matching Go rune positions.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import unescape
import re
import unicodedata

SOURCE_LOCATOR_QUOTE_MAX = 300
_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^\)\n]*\)")
_LINK = re.compile(r"\[([^\]\n]*)\]\([^\)\n]*\)")
_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>|<!--.*?-->")
_SPACE = re.compile(r"\s+")
_NUMERIC_SYMBOLS = set(".,:/+−-%‰<>=≤≥≠")


@dataclass(frozen=True)
class SourceBlock:
    start: int
    end: int
    locator: Mapping[str, object]


@dataclass(frozen=True)
class SourceUnit:
    """One structural source piece that should align to Markdown text."""

    text: str
    locator: Mapping[str, object]


@dataclass(frozen=True)
class _NormalizedMarkdown:
    text: str
    positions: tuple[int, ...]
    ends: tuple[int, ...]


_ALIGN_MIN_RUNES = 2
_ALIGN_INDEX_PREFIX_CHARS = 32
_ALIGN_NUMERIC_SYMBOLS = set(".,:/+−-%‰<>=≤≥≠")


def align_source_blocks(markdown: str, units: Sequence[SourceUnit]) -> list[SourceBlock]:
    """Align complete source units without assigning uncertain text to a page.

    Units are only placed when their normalized text has no unaccounted
    duplicate in the Markdown. Matching is monotonic in source order; an
    ambiguous/displaced unit is skipped so it cannot orphan later units.
    """
    normalized = _normalize_markdown(markdown)
    runes = list(markdown)
    counts: dict[str, int] = {}
    keys: list[str] = []
    for unit in units:
        key = _normalize_key(unit.text)
        keys.append(key)
        counts[key] = counts.get(key, 0) + 1
    matches = _index_normalized_matches(normalized.text, counts)

    last_occurrences = [-1] * len(units)
    for index, key in enumerate(keys):
        positions = matches.get(key, ())
        if len(key) >= _ALIGN_MIN_RUNES and len(positions) == counts[key]:
            last_occurrences[index] = positions[-1]
    suffix_min_last = [-1] * (len(units) + 1)
    for index in range(len(units) - 1, -1, -1):
        minimum = suffix_min_last[index + 1]
        occurrence = last_occurrences[index]
        if occurrence >= 0 and (minimum < 0 or occurrence < minimum):
            minimum = occurrence
        suffix_min_last[index] = minimum

    blocks: list[SourceBlock] = []
    cursor = floor = 0
    for index, unit in enumerate(units):
        key = keys[index]
        if len(key) < _ALIGN_MIN_RUNES:
            continue
        positions = matches.get(key, ())
        if len(positions) != counts[key]:
            continue
        match_index = _lower_bound(positions, cursor)
        if match_index >= len(positions):
            continue
        at = positions[match_index]
        end_index = at + len(key)
        next_occurrence = suffix_min_last[index + 1]
        if cursor <= next_occurrence < end_index:
            continue
        start = _line_lead_start(runes, normalized.positions[at], floor)
        end = normalized.ends[end_index - 1]
        if end_index == len(normalized.text):
            end = len(runes)
        else:
            next_position = normalized.positions[end_index]
            lead = next_position
            while lead > 0 and runes[lead - 1] != "\n":
                lead -= 1
            if lead >= end:
                end = lead
        locator = dict(unit.locator)
        locator["mapping"] = "exact"
        blocks.append(SourceBlock(start, end, locator))
        cursor, floor = end_index, end
    return blocks


def remap_source_blocks(
    blocks: Sequence[SourceBlock], old_text: str, new_text: str
) -> list[SourceBlock]:
    """Re-align verified block text after rewrites; never interpolate gaps."""
    if not blocks or old_text == new_text:
        return list(blocks)
    old_runes = list(old_text)
    units: list[SourceUnit] = []
    for block in blocks:
        if block.start < 0 or block.end > len(old_runes) or block.end <= block.start:
            continue
        block_text = "".join(old_runes[block.start : block.end])
        normalized = _normalize_markdown(block_text).text
        units.append(SourceUnit(normalized, block.locator))
    return align_source_blocks(new_text, units)


def _lower_bound(values: Sequence[int], target: int) -> int:
    low, high = 0, len(values)
    while low < high:
        middle = (low + high) // 2
        if values[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low


def _index_normalized_matches(text: str, counts: Mapping[str, int]) -> dict[str, list[int]]:
    long_keys: dict[str, list[str]] = {}
    short_keys: dict[str, list[str]] = {}
    for key in counts:
        if len(key) < _ALIGN_MIN_RUNES:
            continue
        if len(key) >= _ALIGN_INDEX_PREFIX_CHARS:
            long_keys.setdefault(key[:_ALIGN_INDEX_PREFIX_CHARS], []).append(key)
        else:
            short_keys.setdefault(key[0], []).append(key)

    matches: dict[str, list[int]] = {}
    for position, first in enumerate(text):
        candidates = short_keys.get(first, ())
        for key in candidates:
            if text.startswith(key, position) and _normalized_boundary_ok(text, position, key):
                matches.setdefault(key, []).append(position)
        prefix_end = position + _ALIGN_INDEX_PREFIX_CHARS
        if prefix_end <= len(text):
            for key in long_keys.get(text[position:prefix_end], ()):
                if text.startswith(key, position) and _normalized_boundary_ok(text, position, key):
                    matches.setdefault(key, []).append(position)
    return matches


def _normalized_boundary_ok(text: str, position: int, key: str) -> bool:
    first, last = key[0], key[-1]
    before = text[position - 1] if position else ""
    after_index = position + len(key)
    after = text[after_index] if after_index < len(text) else ""
    left = _is_digit(first) and (
        _is_digit(before) or bool(before) and before in ".,:/+−-"
    )
    right = _is_digit(last) and (_is_digit(after) or bool(after) and after in ".,:/%‰")
    return not left and not right


def _line_lead_start(runes: Sequence[str], position: int, floor: int) -> int:
    start = position
    while start > floor and runes[start - 1] != "\n":
        if position - start >= 16 or _is_letter(runes[start - 1]):
            return position
        start -= 1
    return start


def _normalize_markdown(markdown: str) -> _NormalizedMarkdown:
    runes = list(markdown)
    output: list[str] = []
    positions: list[int] = []
    ends: list[int] = []
    index = 0
    while index < len(runes):
        rune = runes[index]
        if (
            rune == "<"
            and index + 1 < len(runes)
            and (_is_ascii_letter(runes[index + 1]) or runes[index + 1] in "/!")
        ):
            end = _index_rune(runes, ">", index + 1, 4096)
            if end >= 0:
                index = end + 1
                continue
        if rune == "]" and index + 1 < len(runes) and runes[index + 1] == "(":
            end = _index_rune(runes, ")", index + 2, 1 << 20)
            if end >= 0:
                index = end + 1
                continue
        if rune == "&":
            end = _index_rune(runes, ";", index + 1, 32)
            if end >= 0:
                raw = "".join(runes[index : end + 1])
                decoded = unescape(raw)
                if decoded != raw:
                    previous = runes[index - 1] if index > 0 else " "
                    following = runes[end + 1] if end + 1 < len(runes) else " "
                    decoded_runes = list(decoded)
                    for decoded_index, character in enumerate(decoded_runes):
                        before = previous if decoded_index == 0 else decoded_runes[decoded_index - 1]
                        after = following if decoded_index + 1 == len(decoded_runes) else decoded_runes[decoded_index + 1]
                        normalized = _match_rune_neighbors(character, before, after)
                        if normalized is not None:
                            output.append(normalized)
                            positions.append(index)
                            ends.append(end + 1)
                    index = end + 1
                    continue
        before = runes[index - 1] if index > 0 else ""
        after = runes[index + 1] if index + 1 < len(runes) else ""
        normalized = _match_rune_neighbors(rune, before, after)
        if normalized is not None:
            output.append(normalized)
            positions.append(index)
            ends.append(index + 1)
        index += 1
    return _NormalizedMarkdown("".join(output), tuple(positions), tuple(ends))


def _normalize_key(text: str) -> str:
    runes = list(text)
    normalized: list[str] = []
    for index, rune in enumerate(runes):
        before = runes[index - 1] if index else ""
        after = runes[index + 1] if index + 1 < len(runes) else ""
        match = _match_rune_neighbors(rune, before, after)
        if match is not None:
            normalized.append(match)
    return "".join(normalized)


def _match_rune_neighbors(rune: str, before: str, after: str) -> str | None:
    codepoint = ord(rune)
    if 0xFF01 <= codepoint <= 0xFF5E:
        rune = chr(codepoint - 0xFEE0)
    if rune not in _ALIGN_NUMERIC_SYMBOLS:
        return _fold_rune(rune)
    previous_digit = _is_digit(before)
    next_digit = _is_digit(after)
    if (
        (rune in ".,/:" and previous_digit and next_digit)
        or (rune in "-+−" and next_digit)
        or (rune in "%‰" and previous_digit)
        or rune in "<>=≤≥≠"
    ):
        return "-" if rune == "−" else rune
    return _fold_rune(rune)


def _fold_rune(rune: str) -> str | None:
    codepoint = ord(rune)
    if 0xFF01 <= codepoint <= 0xFF5E:
        rune = chr(codepoint - 0xFEE0)
    if not (_is_letter(rune) or _is_digit(rune)):
        return None
    lowered = rune.lower()
    return lowered if len(lowered) == 1 else rune


def _index_rune(runes: Sequence[str], target: str, start: int, limit: int) -> int:
    end = min(len(runes), start + limit)
    for index in range(start, end):
        if runes[index] == target:
            return index
        if runes[index] == "\n" and index + 1 < len(runes) and runes[index + 1] == "\n":
            return -1
    return -1


def _is_letter(character: str) -> bool:
    return bool(character) and unicodedata.category(character).startswith("L")


def _is_digit(character: str) -> bool:
    return bool(character) and unicodedata.category(character) == "Nd"


def _is_ascii_letter(character: str) -> bool:
    return "a" <= character <= "z" or "A" <= character <= "Z"


def text_blocks(content: str) -> list[SourceBlock]:
    """Split passthrough Markdown/TXT into source ranges for each paragraph."""
    blocks: list[SourceBlock] = []
    start = -1
    position = 0
    blank_run = 0
    line_has_text = False
    line_start = 0

    def emit(end: int) -> None:
        nonlocal start
        if start >= 0 and end > start:
            blocks.append(
                SourceBlock(
                    start,
                    end,
                    {"type": "text", "mapping": "exact", "start": start, "end": end},
                )
            )
        start = -1

    for character in content:
        if character == "\n":
            if not line_has_text:
                blank_run += 1
                if blank_run == 1:
                    emit(line_start)
            else:
                blank_run = 0
            line_has_text = False
            line_start = position + 1
        elif character not in " \t\r":
            if not line_has_text and start < 0:
                start = line_start
            line_has_text = True
        position += 1
    emit(position)
    return blocks


def clean_quote(text: str) -> str:
    """Remove Markdown destinations/tags, decode entities and cap at 300 runes."""
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    text = _SPACE.sub(" ", unescape(text)).strip()
    return text[:SOURCE_LOCATOR_QUOTE_MAX]


def _has_normalized_text(text: str) -> bool:
    """Return whether an uncovered gap contains visible text/evidence."""
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _TAG.sub(" ", unescape(text))
    chars = list(text)
    for index, char in enumerate(chars):
        codepoint = ord(char)
        if 0xFF01 <= codepoint <= 0xFF5E:
            char = chr(codepoint - 0xFEE0)
        if char not in _NUMERIC_SYMBOLS:
            if char.isalpha() or char.isdigit():
                return True
            continue
        before = index - 1
        after = index + 1
        while before >= 0 and chars[before] in " \t":
            before -= 1
        while after < len(chars) and chars[after] in " \t":
            after += 1
        previous_digit = before >= 0 and chars[before].isdigit()
        next_digit = after < len(chars) and chars[after].isdigit()
        if (
            (char in ".,/:" and previous_digit and next_digit)
            or (char in "-+−" and next_digit)
            or (char in "%‰" and previous_digit)
            or char in "<>=≤≥≠"
        ):
            return True
    return False


class SourceIndex:
    """Resolve Markdown code-point spans to their original source locations."""

    def __init__(self, markdown: str, blocks: Sequence[SourceBlock]):
        self._markdown = markdown
        self._blocks = tuple(sorted(blocks, key=lambda block: block.start))
        max_end: list[int] = []
        for block in self._blocks:
            max_end.append(max(block.end, max_end[-1] if max_end else block.end))
        self._max_end = tuple(max_end)

    @classmethod
    def build(cls, markdown: str, blocks: Sequence[SourceBlock]) -> SourceIndex | None:
        """Return ``None`` when no parser source mapping was supplied."""
        return cls(markdown, blocks) if blocks else None

    def locators(self, start: int, end: int) -> list[dict[str, object]]:
        """Return source locators overlapping [start, end), each with a quote."""
        if end <= start:
            return []
        start = max(start, 0)
        end = min(end, len(self._markdown))
        if end <= start:
            return []
        index = bisect_right(self._max_end, start)
        output: list[dict[str, object]] = []
        covered = start
        partial = False
        for block in self._blocks[index:]:
            if block.start >= end:
                break
            low, high = max(block.start, start), min(block.end, end)
            if high <= low:
                continue
            if low > covered and _has_normalized_text(self._markdown[covered:low]):
                partial = True
            covered = max(covered, high)
            quote = _full_quote(self._markdown[low:high])
            if not quote and block.locator.get("type") != "pdf":
                continue
            locator = _clone_locator(block.locator)
            if quote:
                locator["quote"] = quote
            else:
                locator.pop("quote", None)
            output = append_locator(output, locator)
        if covered < end and _has_normalized_text(self._markdown[covered:end]):
            partial = True
        if partial:
            for locator in output:
                locator["partial"] = True
        return output

    def locators_at(self, position: int) -> list[dict[str, object]]:
        """Return containing locators for an image/text marker, without quotes."""
        if position < 0:
            return []
        index = bisect_right(self._max_end, position)
        output: list[dict[str, object]] = []
        for block in self._blocks[index:]:
            if block.start > position:
                break
            if block.end > position:
                locator = _clone_locator(block.locator)
                locator.pop("quote", None)
                output.append(locator)
        return output


def _full_quote(text: str) -> str:
    text = _IMAGE.sub(" ", text)
    text = _LINK.sub(r"\1", text)
    text = _TAG.sub(" ", text)
    return _SPACE.sub(" ", unescape(text)).strip()


def _clone_locator(locator: Mapping[str, object]) -> dict[str, object]:
    cloned = dict(locator)
    if isinstance(cloned.get("bbox"), Sequence) and not isinstance(
        cloned["bbox"], (str, bytes)
    ):
        cloned["bbox"] = list(cloned["bbox"])
    return cloned


def append_locator(
    locators: list[dict[str, object]], locator: Mapping[str, object]
) -> list[dict[str, object]]:
    """Append a locator, folding it into the last entry when ranges connect."""
    cloned = _clone_locator(locator)
    if locators and _fold_into(locators[-1], cloned):
        return locators
    locators.append(cloned)
    return locators


def _fold_into(last: dict[str, object], locator: Mapping[str, object]) -> bool:
    for key in ("type", "partial", "mapping", "source_hash", "source_id"):
        if last.get(key, _ZERO.get(key)) != locator.get(key, _ZERO.get(key)):
            return False
    kind = locator.get("type")
    if kind == "pdf":
        if last.get("page", 0) != locator.get("page", 0):
            return False
        if last.get("bbox") or locator.get("bbox"):
            return False
    elif kind == "slide":
        if last.get("slide", 0) != locator.get("slide", 0):
            return False
    elif kind == "section":
        if last.get("section", 0) != locator.get("section", 0):
            return False
    elif kind == "sheet":
        if last.get("sheet", "") != locator.get("sheet", ""):
            return False
        if locator.get("row_start", 0) > last.get("row_end", 0) + 1:
            return False
        if locator.get("row_end", 0) < last.get("row_start", 0):
            return False
        last["row_start"] = min(last.get("row_start", 0), locator.get("row_start", 0))
        last["row_end"] = max(last.get("row_end", 0), locator.get("row_end", 0))
    elif kind == "text":
        if locator.get("start", 0) > last.get("end", 0) + 2:
            return False
        if locator.get("end", 0) < last.get("start", 0):
            return False
        last["start"] = min(last.get("start", 0), locator.get("start", 0))
        last["end"] = max(last.get("end", 0), locator.get("end", 0))
    else:
        return False
    last_quote = str(last.get("quote", ""))
    next_quote = str(locator.get("quote", ""))
    if next_quote:
        last["quote"] = f"{last_quote} {next_quote}" if last_quote else next_quote
    return True


_ZERO = {
    "type": "",
    "partial": False,
    "mapping": "",
    "source_hash": "",
    "source_id": "",
}
_LOCATOR_ZERO = {
    "partial": False,
    "quote": "",
    "source_id": "",
    "source_hash": "",
    "mapping": "",
    "type": "",
    "page": 0,
    "block": 0,
    "slide": 0,
    "sheet": "",
    "row_start": 0,
    "row_end": 0,
    "start": 0,
    "end": 0,
    "start_ms": 0,
    "end_ms": 0,
    "section": 0,
    "title": "",
    "bbox": [],
}


def merge_locators(
    first: Sequence[Mapping[str, object]], second: Sequence[Mapping[str, object]]
) -> list[dict[str, object]]:
    """Union locator lists in order, dropping exact duplicates."""
    if not second:
        return [_clone_locator(locator) for locator in first]
    if not first:
        return [_clone_locator(locator) for locator in second]
    output = [_clone_locator(locator) for locator in first]
    for locator in second:
        if not any(_same_locator(existing, locator) for existing in output):
            output.append(_clone_locator(locator))
    return output


def _same_locator(first: Mapping[str, object], second: Mapping[str, object]) -> bool:
    return all(
        first.get(key, default) == second.get(key, default)
        for key, default in _LOCATOR_ZERO.items()
    )


__all__ = [
    "SOURCE_LOCATOR_QUOTE_MAX",
    "SourceBlock",
    "SourceIndex",
    "SourceUnit",
    "align_source_blocks",
    "append_locator",
    "clean_quote",
    "merge_locators",
    "remap_source_blocks",
    "text_blocks",
]
