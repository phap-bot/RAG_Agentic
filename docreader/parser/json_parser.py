"""JSON parser and semantic Markdown splitter.

This module mirrors the Go ``SimpleFormatReader`` JSON path.  JSON arrays are
represented as index-keyed objects so every emitted fenced block remains a
valid JSON object and nested paths are preserved when large documents are
split across blocks.
"""

from __future__ import annotations

import json
from typing import Any, MutableMapping, Sequence

from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser

DEFAULT_JSON_CHUNK_SIZE = 1536
MIN_JSON_CHUNK_SIZE = DEFAULT_JSON_CHUNK_SIZE - 200


class _JSONNumber(str):
    """A JSON number retaining the source token used by Go's json.Number."""


def _trim_bom(data: bytes) -> bytes:
    return data[3:] if data.startswith(b"\xef\xbb\xbf") else data


def _reject_non_json_constant(value: str) -> None:
    # Go's encoding/json rejects NaN and Infinity, while Python's decoder
    # accepts them by default.
    raise ValueError(value)


def _decode_json(data: bytes) -> Any:
    try:
        return json.loads(
            _trim_bom(data).decode("utf-8"),
            parse_int=_JSONNumber,
            parse_float=_JSONNumber,
            parse_constant=_reject_non_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("invalid JSON content") from exc


def validate_json_content(data: bytes) -> None:
    """Validate JSON after removing a leading UTF-8 BOM.

    The error text intentionally matches the Go validator because callers use
    it for user-facing upload errors.
    """

    payload = _trim_bom(data)
    if not payload:
        raise ValueError("empty JSON content")
    _decode_json(payload)


def _list_to_dict_preprocess(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _list_to_dict_preprocess(item) for key, item in value.items()}
    if isinstance(value, list):
        return {str(index): _list_to_dict_preprocess(item) for index, item in enumerate(value)}
    return value


def _compact_json_size(value: Any) -> int:
    encoded = _go_json_dumps(value, separators=(",", ":")).encode("utf-8")
    return len(encoded)


def _format_value(value: Any) -> str:
    return _go_json_dumps(
        value,
        indent=2,
    )


def _go_json_dumps(value: Any, **kwargs: Any) -> str:
    """Serialize JSON with Go's readable HTML and source-number behavior."""
    indent = kwargs.get("indent")
    separators = kwargs.get("separators", (", ", ": "))
    return _serialize_json(value, indent=indent, separators=separators)


def _serialize_json(value: Any, *, indent: Any, separators: tuple[str, str], level: int = 0) -> str:
    if isinstance(value, _JSONNumber):
        return str(value)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [
            f"{json.dumps(key, ensure_ascii=False)}{separators[1]}"
            f"{_serialize_json(value[key], indent=indent, separators=separators, level=level + 1)}"
            for key in sorted(value)
        ]
        if indent is None:
            return "{" + separators[0].join(items) + "}"
        unit = " " * indent if isinstance(indent, int) else indent
        child_prefix = unit * (level + 1)
        prefix = unit * level
        return "{\n" + child_prefix + (",\n" + child_prefix).join(items) + "\n" + prefix + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        items = [
            _serialize_json(item, indent=indent, separators=separators, level=level + 1)
            for item in value
        ]
        if indent is None:
            return "[" + separators[0].join(items) + "]"
        unit = " " * indent if isinstance(indent, int) else indent
        child_prefix = unit * (level + 1)
        prefix = unit * level
        return "[\n" + child_prefix + (",\n" + child_prefix).join(items) + "\n" + prefix + "]"
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    return encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _sorted_keys(value: MutableMapping[str, Any]) -> list[str]:
    keys = list(value)
    try:
        numeric = [(int(key), key) for key in keys]
    except (TypeError, ValueError):
        return sorted(keys)
    return [key for _, key in sorted(numeric, key=lambda item: item[0])]


def _can_split_dict(value: MutableMapping[str, Any]) -> bool:
    if len(value) > 1:
        return True
    if len(value) == 1:
        nested = next(iter(value.values()))
        return isinstance(nested, dict) and len(nested) > 1
    return False


def _set_nested_dict(target: MutableMapping[str, Any], path: Sequence[str], value: Any) -> None:
    if not path:
        return
    current: MutableMapping[str, Any] = target
    for key in path[:-1]:
        nested = current.get(key)
        if not isinstance(nested, dict):
            nested = {}
            current[key] = nested
        current = nested
    current[path[-1]] = value


def _recursive_json_split(
    value: Any,
    current_path: Sequence[str] | None = None,
    chunks: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    path = list(current_path or [])
    chunks = chunks if chunks is not None else [{}]

    if not isinstance(value, dict):
        if path and chunks:
            _set_nested_dict(chunks[-1], path, value)
        return chunks

    for key in _sorted_keys(value):
        item = value[key]
        new_path = [*path, key]
        chunk_size = _compact_json_size(chunks[-1])
        item_size = _compact_json_size({key: item})
        remaining = DEFAULT_JSON_CHUNK_SIZE - chunk_size

        if item_size <= remaining:
            _set_nested_dict(chunks[-1], new_path, item)
            continue

        if chunk_size >= MIN_JSON_CHUNK_SIZE:
            chunks.append({})

        normalized = _list_to_dict_preprocess(item)
        if isinstance(normalized, dict) and _can_split_dict(normalized):
            chunks = _recursive_json_split(normalized, new_path, chunks)
        else:
            _set_nested_dict(chunks[-1], new_path, item)

    return chunks


def json_to_markdown(data: bytes) -> str:
    """Convert JSON bytes into one or more fenced ``json`` blocks."""

    validate_json_content(data)
    normalized = _list_to_dict_preprocess(_decode_json(data))

    if _compact_json_size(normalized) <= DEFAULT_JSON_CHUNK_SIZE:
        return f"```json\n{_format_value(normalized)}\n```"

    blocks = [
        f"```json\n{_format_value(chunk)}\n```"
        for chunk in _recursive_json_split(normalized)
        if chunk
    ]
    return "\n\n".join(blocks) or f"```json\n{_format_value(normalized)}\n```"


class JSONParser(BaseParser):
    """Parse JSON into the markdown representation used by Go readers."""

    def parse_into_text(self, content: bytes) -> Document:
        return Document(content=json_to_markdown(content))


__all__ = [
    "DEFAULT_JSON_CHUNK_SIZE",
    "MIN_JSON_CHUNK_SIZE",
    "JSONParser",
    "json_to_markdown",
    "validate_json_content",
]
