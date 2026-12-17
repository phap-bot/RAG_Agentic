"""Source-position indexing and citation locators for parsed documents.

Behavioral port of Go's ``internal/sourceloc/assign.go``. All Markdown
positions are Unicode code-point offsets, matching Go rune positions.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from html import unescape
import re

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
    "append_locator",
    "clean_quote",
    "merge_locators",
    "text_blocks",
]
