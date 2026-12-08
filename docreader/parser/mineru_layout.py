"""MinerU layout metadata and markdown source-block alignment.

MinerU emits two related layout formats: legacy ``content_list.json`` and
DocVortex MiddleJson 2.0.  This module keeps their decoding and alignment
separate from the HTTP transport while returning the domain's source-block
wire shape (code-point offsets plus a JSON-compatible locator mapping).
"""

from __future__ import annotations

from collections import Counter
import html
import json
import math
from dataclasses import dataclass
import re
from typing import Any, Mapping, Optional, Sequence
import zipfile
import io


_BOX_SCALE = 1000.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class _Unit:
    text: str
    locator: dict[str, Any]


@dataclass(frozen=True)
class _Normalized:
    text: str
    positions: tuple[int, ...]
    ends: tuple[int, ...]


def _raw_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return list(value)
    return []


def _content_item_text(item: Mapping[str, Any]) -> str:
    parts: list[str] = [str(item.get("text") or "")]
    parts.extend(_raw_strings(item.get("table_caption")))
    parts.extend(_raw_strings(item.get("image_caption")))
    table_body = item.get("table_body")
    if isinstance(table_body, str) and table_body:
        parts.append(_HTML_TAG_RE.sub(" ", table_body))
    parts.append(str(item.get("code_body") or ""))
    parts.extend(_raw_strings(item.get("list_items")))
    return " ".join(parts).strip()


def _normalized_box(box: Any) -> Optional[list[float]]:
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if (
        not values[2] > values[0]
        or not values[3] > values[1]
        or any(not math.isfinite(value) or value < 0 or value > 1 for value in values)
    ):
        return None
    return values


def _legacy_box(box: Any) -> Optional[list[float]]:
    if not isinstance(box, list) or len(box) != 4:
        return None
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError):
        return None
    if (
        not values[2] > values[0]
        or not values[3] > values[1]
        or any(not math.isfinite(value) or value < 0 or value > _BOX_SCALE for value in values)
    ):
        return None
    return [value / _BOX_SCALE for value in values]


def _decode_content_list(raw: bytes | str | Any) -> list[Mapping[str, Any]]:
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).strip()
        if not raw:
            return []
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return []
    elif isinstance(raw, str):
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return []
    else:
        value = raw
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError):
            return []
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def extract_mineru_content_list_from_zip(zip_data: bytes) -> Optional[bytes]:
    """Prefer valid MiddleJson 2.0, then the shallowest legacy content list."""

    try:
        archive = zipfile.ZipFile(io.BytesIO(zip_data))
    except (OSError, zipfile.BadZipFile):
        return None
    with archive:
        candidates = [
            info
            for info in archive.infolist()
            if info.filename.lower().endswith(("middle_json.json", "content_list.json"))
        ]
        candidates.sort(
            key=lambda info: (
                not info.filename.lower().endswith("middle_json.json"),
                info.filename.count("/"),
                info.filename,
            )
        )
        for info in candidates:
            try:
                data = archive.read(info)
            except OSError:
                continue
            if info.filename.lower().endswith("middle_json.json"):
                try:
                    document = json.loads(data)
                except (TypeError, ValueError):
                    continue
                if not isinstance(document, Mapping):
                    continue
                if (
                    document.get("schema") != "docvortex.middle"
                    or document.get("schema_version") != "2.0"
                ):
                    continue
            return data
    return None


def extract_mineru_content_list_from_response(
    response_body: bytes | str | Mapping[str, Any], result_key: str
) -> Optional[bytes]:
    """Extract a legacy result entry's ``content_list`` as JSON bytes."""

    try:
        envelope = (
            response_body
            if isinstance(response_body, Mapping)
            else json.loads(response_body)
        )
    except (TypeError, ValueError):
        return None
    results = envelope.get("results") if isinstance(envelope, Mapping) else None
    entry = results.get(result_key) if isinstance(results, Mapping) else None
    if not isinstance(entry, Mapping) or "content_list" not in entry:
        return None
    content_list = entry.get("content_list")
    if isinstance(content_list, str):
        return content_list.encode()
    try:
        return json.dumps(content_list, ensure_ascii=False).encode()
    except (TypeError, ValueError):
        return None


def _middle_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    return "".join(
        _middle_text(item.get("content"))
        for item in value
        if isinstance(item, Mapping)
    )


def _middle_units(
    block: Mapping[str, Any], page: int, source_id: str, parent_box: Any = None
) -> list[_Unit]:
    box = block.get("bbox")
    if not isinstance(box, list) or not box:
        box = parent_box
    locator: dict[str, Any] = {
        "type": "pdf",
        "page": page,
        "source_id": source_id,
    }
    normalized = _normalized_box(box)
    if normalized is not None:
        locator["bbox"] = normalized

    block_type = str(block.get("type") or "")
    if block_type in {"list", "index", "table", "image", "chart", "code"}:
        content = block.get("content")
        if not isinstance(content, list):
            return []
        units: list[_Unit] = []
        for index, child in enumerate(content):
            if isinstance(child, Mapping):
                units.extend(
                    _middle_units(child, page, f"{source_id}/{index}", box)
                )
        return units

    text = _middle_text(block.get("content"))
    if block_type in {"table_body", "chart_body"}:
        text = html.unescape(_HTML_TAG_RE.sub(" ", text))
    if not text.strip():
        return []
    return [_Unit(text=text, locator=locator)]


def _legacy_units(raw: bytes | str | Any) -> list[_Unit]:
    units: list[_Unit] = []
    for index, item in enumerate(_decode_content_list(raw)):
        page_idx = item.get("page_idx")
        if isinstance(page_idx, bool) or not isinstance(page_idx, int) or page_idx < 0:
            continue
        locator: dict[str, Any] = {
            "type": "pdf",
            "page": page_idx + 1,
            "source_id": f"mineru:legacy:{page_idx}:{index}",
        }
        box = _legacy_box(item.get("bbox"))
        if box is not None:
            locator["bbox"] = box
        text = _content_item_text(item)
        if text:
            units.append(_Unit(text=text, locator=locator))
    return units


def _middle_units_from_document(raw: bytes | str | Any) -> Optional[list[_Unit]]:
    try:
        document = json.loads(raw) if isinstance(raw, (bytes, str)) else raw
    except (TypeError, ValueError):
        return None
    if not isinstance(document, Mapping):
        return None
    if document.get("schema") != "docvortex.middle" or document.get("schema_version") != "2.0":
        return None
    pages = document.get("pages")
    if not isinstance(pages, list):
        return None
    units: list[_Unit] = []
    previous_page = -1
    for page_entry in pages:
        if not isinstance(page_entry, Mapping):
            return None
        page_idx = page_entry.get("page_idx")
        if isinstance(page_idx, bool) or not isinstance(page_idx, int) or page_idx <= previous_page:
            return None
        previous_page = page_idx
        blocks = page_entry.get("blocks")
        if not isinstance(blocks, list):
            return None
        previous_block = -1
        for block in blocks:
            if not isinstance(block, Mapping):
                return None
            index = block.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index <= previous_block:
                return None
            previous_block = index
            units.extend(_middle_units(block, page_idx + 1, f"mineru:2:{page_idx}:{index}"))
    return units


def _match_rune(chars: Sequence[str], index: int) -> Optional[str]:
    value = chars[index]
    codepoint = ord(value)
    if 0xFF01 <= codepoint <= 0xFF5E:
        value = chr(codepoint - 0xFEE0)
    if value in ". ,:/+−-%‰<>=≤≥≠".replace(" ", ""):
        before, after = index - 1, index + 1
        while before >= 0 and chars[before] in " \t":
            before -= 1
        while after < len(chars) and chars[after] in " \t":
            after += 1
        previous_digit = before >= 0 and chars[before].isdigit()
        next_digit = after < len(chars) and chars[after].isdigit()
        semantic = (
            (value in ".,/:" and previous_digit and next_digit)
            or (value in "+-−" and next_digit)
            or (value in "%‰" and previous_digit)
            or value in "<>=≤≥≠"
        )
        if semantic:
            return "-" if value == "−" else value
    if value.isalpha() or value.isdigit():
        return value.lower()
    return None


def _normalize_key(text: str) -> str:
    chars = list(text)
    return "".join(value for i in range(len(chars)) if (value := _match_rune(chars, i)))


def _normalize_markdown(markdown: str) -> _Normalized:
    chars = list(markdown)
    output: list[str] = []
    positions: list[int] = []
    ends: list[int] = []
    index = 0
    while index < len(chars):
        char = chars[index]
        if (
            char == "<"
            and index + 1 < len(chars)
            and (_ASCII_LETTER_RE.fullmatch(chars[index + 1]) or chars[index + 1] in "/!")
        ):
            try:
                end = chars.index(">", index + 1, min(len(chars), index + 4097))
            except ValueError:
                end = -1
            if end >= 0:
                index = end + 1
                continue
        if char == "]" and index + 1 < len(chars) and chars[index + 1] == "(":
            try:
                end = chars.index(")", index + 2, min(len(chars), index + 1_000_001))
            except ValueError:
                end = -1
            if end >= 0:
                index = end + 1
                continue
        if char == "&":
            try:
                end = chars.index(";", index + 1, min(len(chars), index + 33))
            except ValueError:
                end = -1
            if end >= 0:
                decoded = html.unescape("".join(chars[index : end + 1]))
                if decoded != "".join(chars[index : end + 1]):
                    for decoded_char in decoded:
                        value = _match_rune([decoded_char], 0)
                        if value:
                            output.append(value)
                            positions.append(index)
                            ends.append(end + 1)
                    index = end + 1
                    continue
        value = _match_rune(chars, index)
        if value:
            output.append(value)
            positions.append(index)
            ends.append(index + 1)
        index += 1
    return _Normalized("".join(output), tuple(positions), tuple(ends))


def _normalized_matches(text: str, key: str) -> list[int]:
    if not key:
        return []
    positions: list[int] = []
    start = 0
    first, last = key[0], key[-1]
    while True:
        at = text.find(key, start)
        if at < 0:
            break
        before = text[at - 1] if at else ""
        after = text[at + len(key)] if at + len(key) < len(text) else ""
        left = first.isdigit() and bool(before) and (
            before.isdigit() or before in ".,:/+−-"
        )
        right = last.isdigit() and bool(after) and (
            after.isdigit() or after in ".,:/%‰"
        )
        if not left and not right:
            positions.append(at)
        start = at + 1
    return positions


def _line_lead_start(markdown: str, position: int, floor: int) -> int:
    start = position
    while start > floor and markdown[start - 1] != "\n" and position - start < 16:
        if markdown[start - 1].isalpha():
            return position
        start -= 1
    return start


def align_mineru_units(markdown: str, units: Sequence[_Unit]) -> list[dict[str, Any]]:
    """Align complete MinerU units without assigning unmatched gaps."""

    normalized = _normalize_markdown(markdown)
    counts = Counter(_normalize_key(unit.text) for unit in units)
    matches: dict[str, list[int]] = {}
    blocks: list[dict[str, Any]] = []
    cursor = 0
    floor = 0
    for unit in units:
        key = _normalize_key(unit.text)
        if len(key) < 2:
            continue
        if key not in matches:
            matches[key] = _normalized_matches(normalized.text, key)
        positions = matches[key]
        if len(positions) != counts[key]:
            continue
        at = next((position for position in positions if position >= cursor), None)
        if at is None:
            continue
        start = _line_lead_start(markdown, normalized.positions[at], floor)
        end_index = at + len(key)
        end = normalized.ends[end_index - 1]
        if end_index == len(normalized.text):
            end = len(markdown)
        else:
            next_position = normalized.positions[end_index]
            lead = next_position
            while lead > 0 and markdown[lead - 1] != "\n":
                lead -= 1
            if lead >= end:
                end = lead
        locator = dict(unit.locator)
        locator["mapping"] = "exact"
        blocks.append({"start": start, "end": end, "locator": locator})
        cursor = end_index
        floor = end
    return blocks


def mineru_source_blocks(
    markdown: str, content_list: bytes | str | Any, file_type: str
) -> list[dict[str, Any]]:
    """Build source blocks for PDF/image MinerU output."""

    file_type = (file_type or "").strip().lower().lstrip(".")
    if file_type != "pdf" and file_type not in {"jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp"}:
        return []
    if not content_list:
        return []
    raw = content_list.encode() if isinstance(content_list, str) else content_list
    if isinstance(raw, (bytes, bytearray)) and raw.lstrip().startswith(b"{"):
        units = _middle_units_from_document(bytes(raw))
        if units is None:
            return []
    else:
        units = _legacy_units(raw)
    return align_mineru_units(markdown, units)


__all__ = [
    "align_mineru_units",
    "extract_mineru_content_list_from_response",
    "extract_mineru_content_list_from_zip",
    "mineru_source_blocks",
]
