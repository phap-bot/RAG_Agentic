"""Format and semantically split JSON documents into searchable Markdown."""

from __future__ import annotations

import json
import re
from typing import Any


DEFAULT_JSON_CHUNK_SIZE = 1536
MIN_JSON_CHUNK_SIZE = DEFAULT_JSON_CHUNK_SIZE - 200
_INTEGER_KEY = re.compile(r"^[+-]?[0-9]+$")


class EmptyJSONContentError(ValueError):
    """Raised when the input is empty after removing a UTF-8 BOM."""


class InvalidJSONContentError(ValueError):
    """Raised when the document is not one complete JSON value."""


class _JSONNumber(str):
    """A JSON number token kept verbatim, like encoding/json.Decoder.UseNumber."""


def validate_json_content(data: bytes | str) -> None:
    """Validate strict JSON, allowing the UTF-8 BOM accepted by Go's parser."""
    text = _decode_input(data)
    if not text.strip():
        raise EmptyJSONContentError("empty JSON content")
    _load_json(text)


def json_to_markdown(data: bytes | str) -> str:
    """Return fenced JSON blocks, retaining nested paths across split blocks.

    Arrays are converted to index-keyed objects to make recursive splitting
    uniform. Small documents remain one block; larger objects are split on
    stable key boundaries while preserving each block as a valid JSON object.
    """
    text = _decode_input(data)
    if not text.strip():
        raise EmptyJSONContentError("empty JSON content")
    parsed = _load_json(text)
    normalized = _lists_to_dict(parsed)
    if _json_size(normalized) <= DEFAULT_JSON_CHUNK_SIZE:
        return _wrap_code_block(_format_json(normalized))

    chunks = _recursive_json_split(normalized, (), None)
    blocks = [
        _wrap_code_block(_format_json(chunk))
        for chunk in chunks
        if chunk
    ]
    if not blocks:
        return _wrap_code_block(_format_json(normalized))
    return "\n\n".join(blocks)


def _decode_input(data: bytes | str) -> str:
    if isinstance(data, bytes):
        if data.startswith(b"\xef\xbb\xbf"):
            data = data[3:]
        # encoding/json accepts invalid UTF-8 inside JSON strings and replaces
        # it with U+FFFD during decoding.
        return data.decode("utf-8", errors="replace")
    if not isinstance(data, str):
        raise TypeError("JSON content must be bytes or string")
    return data.removeprefix("\ufeff")


def _load_json(text: str) -> Any:
    def reject_constant(_value: str) -> Any:
        raise ValueError("invalid JSON content")

    try:
        parsed = json.loads(
            text,
            parse_int=_JSONNumber,
            parse_float=_JSONNumber,
            parse_constant=reject_constant,
        )
        return _replace_invalid_unicode(parsed)
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise InvalidJSONContentError("invalid JSON content") from exc


def _replace_invalid_unicode(value: Any) -> Any:
    if isinstance(value, _JSONNumber):
        return value
    if isinstance(value, str):
        result: list[str] = []
        index = 0
        while index < len(value):
            codepoint = ord(value[index])
            if 0xD800 <= codepoint <= 0xDBFF:
                if index + 1 < len(value):
                    low = ord(value[index + 1])
                    if 0xDC00 <= low <= 0xDFFF:
                        result.append(chr(
                            0x10000 + ((codepoint - 0xD800) << 10) + (low - 0xDC00)
                        ))
                        index += 2
                        continue
                result.append("\ufffd")
            elif 0xDC00 <= codepoint <= 0xDFFF:
                result.append("\ufffd")
            else:
                result.append(value[index])
            index += 1
        return "".join(result)
    if isinstance(value, list):
        return [_replace_invalid_unicode(item) for item in value]
    if isinstance(value, dict):
        return {
            _replace_invalid_unicode(key): _replace_invalid_unicode(item)
            for key, item in value.items()
        }
    return value


def _lists_to_dict(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _lists_to_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return {str(index): _lists_to_dict(item) for index, item in enumerate(value)}
    return value


def _recursive_json_split(
    value: Any,
    current_path: tuple[str, ...],
    chunks: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    if chunks is None:
        chunks = [{}]
    if not isinstance(value, dict):
        if current_path and chunks:
            _set_nested_dict(chunks[-1], current_path, value)
        return chunks

    for key in _sorted_keys(value):
        item = value[key]
        new_path = (*current_path, key)
        chunk_size = _json_size(chunks[-1])
        item_size = _json_size({key: item})
        remaining = DEFAULT_JSON_CHUNK_SIZE - chunk_size
        if item_size <= remaining:
            _set_nested_dict(chunks[-1], new_path, item)
            continue

        if chunk_size >= MIN_JSON_CHUNK_SIZE:
            chunks.append({})

        normalized = _lists_to_dict(item)
        if isinstance(normalized, dict) and _can_split_dict(normalized):
            chunks = _recursive_json_split(normalized, new_path, chunks)
        else:
            _set_nested_dict(chunks[-1], new_path, item)
    return chunks


def _set_nested_dict(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    if not path:
        return
    current = target
    for key in path[:-1]:
        child = current.get(key)
        if not isinstance(child, dict):
            child = {}
            current[key] = child
        current = child
    current[path[-1]] = value


def _can_split_dict(value: dict[str, Any]) -> bool:
    while len(value) == 1:
        child = next(iter(value.values()))
        if not isinstance(child, dict):
            return False
        value = child
    return len(value) > 1


def _sorted_keys(value: dict[str, Any]) -> list[str]:
    keys = list(value)
    numeric: dict[str, int] = {}
    for key in keys:
        if not _INTEGER_KEY.fullmatch(key):
            return sorted(keys)
        try:
            number = int(key)
        except ValueError:
            return sorted(keys)
        if not -(1 << 63) <= number < (1 << 63):
            return sorted(keys)
        numeric[key] = number
    return sorted(keys, key=lambda key: (numeric[key], key))


def _json_size(value: Any) -> int:
    return len(_encode_json(value, pretty=False).encode("utf-8"))


def _format_json(value: Any) -> str:
    return _encode_json(value, pretty=True)


def _encode_json(value: Any, *, pretty: bool, level: int = 0) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, _JSONNumber):
        return str(value)
    if isinstance(value, str):
        return _encode_string(value)
    if isinstance(value, dict):
        if not value:
            return "{}"
        keys = sorted(value)
        if not pretty:
            return "{" + ",".join(
                _encode_string(key) + ":" + _encode_json(value[key], pretty=False)
                for key in keys
            ) + "}"
        indent = "  " * (level + 1)
        closing = "  " * level
        return "{\n" + ",\n".join(
            indent + _encode_string(key) + ": "
            + _encode_json(value[key], pretty=True, level=level + 1)
            for key in keys
        ) + "\n" + closing + "}"
    if isinstance(value, list):
        if not value:
            return "[]"
        if not pretty:
            return "[" + ",".join(
                _encode_json(item, pretty=False) for item in value
            ) + "]"
        indent = "  " * (level + 1)
        closing = "  " * level
        return "[\n" + ",\n".join(
            indent + _encode_json(item, pretty=True, level=level + 1)
            for item in value
        ) + "\n" + closing + "]"
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def _encode_string(value: str) -> str:
    # Go's SetEscapeHTML(false) keeps HTML punctuation, while encoding/json
    # still escapes the two JavaScript line separators.
    return (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _wrap_code_block(content: str) -> str:
    return f"```json\n{content}\n```"


__all__ = [
    "DEFAULT_JSON_CHUNK_SIZE",
    "MIN_JSON_CHUNK_SIZE",
    "EmptyJSONContentError",
    "InvalidJSONContentError",
    "json_to_markdown",
    "validate_json_content",
]
