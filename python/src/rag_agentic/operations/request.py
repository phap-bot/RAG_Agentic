"""Validate model supplied operation parameters and build an HTTP call.

Ported from Tencent/WeKnora's ``internal/agent/operations/request.go``; see
the repository LICENSE. The operation definition remains an allow-list: extra
model keys are errors, and only declared parameters reach the request.
"""

from __future__ import annotations

import json
import math
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Mapping
from urllib.parse import quote, urlencode

from rag_agentic.operations.contracts import Operation, Param


DEFAULT_MAX_STRING_BYTES = 4_096
DEFAULT_MAX_LIST_ITEMS = 100
MAX_AGENT_STRING_BYTES = 200_000 * 4
_PARAM_TYPES = {"string", "integer", "number", "boolean", "string_list", "integer_list"}


class ParamError(ValueError):
    """A parameter validation error that can be corrected by the model."""

    def __init__(self, param: str, message: str) -> None:
        self.param = param
        self.message = message
        super().__init__(f"{param}: {message}" if param else message)


@dataclass
class Call:
    """A validated HTTP request; ``body`` is absent when no body is declared."""

    method: str
    path: str
    query: dict[str, list[str]] = field(default_factory=dict)
    body: bytes | None = None

    @property
    def uri(self) -> str:
        if not self.query:
            return self.path
        pairs = [(key, value) for key in sorted(self.query) for value in self.query[key]]
        return f"{self.path}?{urlencode(pairs)}"


def build_call(operation: Operation, params: Mapping[str, Any]) -> Call:
    """Validate inputs and assemble an operation's escaped path, query, body."""
    known = {param.name for param in operation.params}
    for name in params:
        if name not in known:
            allowed = ", ".join(sorted(known)) if known else "(none)"
            raise ParamError(name, f"unknown parameter; allowed: {allowed}")

    path_values: dict[str, str] = {}
    query: dict[str, list[str]] = {}
    body: dict[str, Any] = {}
    for param in operation.params:
        raw = params.get(param.name)
        present = param.name in params and raw is not None
        if not present:
            if param.required:
                raise ParamError(param.name, "is required")
            continue

        preserve_content = (
            param.location == "body"
            and param.wire_key == "content"
            and operation.id in {"knowledge.create_manual", "knowledge.update_manual"}
        )
        value = _decode_param(param, raw, preserve_content)
        if param.location == "path":
            if type(value) is int:
                path_values[param.wire_key] = str(value)
            else:
                catch_all = operation.route.endswith(f"/*{param.wire_key}")
                _validate_path(param, value, catch_all)
                path_values[param.wire_key] = value
        elif param.location == "query":
            encoded_values = value if isinstance(value, list) else [value]
            query[param.wire_key] = [_query_value(item) for item in encoded_values]
        elif param.location == "body":
            _assign_body(body, param.wire_key, value)
        else:
            raise ValueError(f"unsupported parameter location {param.location!r}")

    path = _render_path(operation.route, path_values)
    encoded_body = _marshal_body(body) if operation.has_body else None
    return Call(operation.method, path, query, encoded_body)


def _decode_param(param: Param, value: Any, preserve_content: bool) -> Any:
    kind = param.type
    if kind not in _PARAM_TYPES:
        raise ParamError(param.name, "unsupported type")
    if kind == "string":
        if not isinstance(value, str):
            raise ParamError(param.name, "must be a string")
        text = value if preserve_content else value.strip()
        _validate_string(param, text)
        if not text.strip() and param.required and not param.allow_empty:
            raise ParamError(param.name, "must not be empty")
        return text
    if kind == "string_list":
        if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
            raise ParamError(param.name, "must be an array of strings")
        limit = param.max_items if param.max_items > 0 else DEFAULT_MAX_LIST_ITEMS
        if len(value) > limit:
            raise ParamError(param.name, f"accepts at most {limit} items")
        if param.required and not param.allow_empty and not value:
            raise ParamError(param.name, "must not be empty")
        output = []
        for item in value:
            text = item.strip()
            if not text:
                raise ParamError(param.name, "must not contain empty items")
            _validate_string(param, text)
            output.append(text)
        return output
    if kind == "integer_list":
        if not isinstance(value, list):
            raise ParamError(param.name, "must be an array of integers")
        limit = param.max_items if param.max_items > 0 else DEFAULT_MAX_LIST_ITEMS
        if len(value) > limit or (param.required and not param.allow_empty and not value):
            if len(value) > limit:
                raise ParamError(param.name, f"accepts at most {limit} items")
            raise ParamError(param.name, "must not be empty")
        try:
            return [_decode_integer(param, item) for item in value]
        except ParamError as exc:
            raise ParamError(param.name, "must be an array of integers") from exc
    if kind == "integer":
        return _decode_integer(param, value)
    if kind == "number":
        if type(value) not in (int, float):
            raise ParamError(param.name, "must be a number")
        try:
            number = float(value)
        except (OverflowError, ValueError):
            raise ParamError(param.name, "must be a number") from None
        if not math.isfinite(number):
            raise ParamError(param.name, "must be a number")
        return number
    if type(value) is not bool:
        raise ParamError(param.name, "must be a boolean")
    return value


def _decode_integer(param: Param, value: Any) -> int:
    if type(value) is not int or not -(2**63) <= value <= 2**63 - 1:
        raise ParamError(param.name, "must be an integer")
    if param.maximum > 0 and not param.minimum <= value <= param.maximum:
        raise ParamError(param.name, f"must be between {param.minimum} and {param.maximum}")
    return value


def _validate_string(param: Param, value: str) -> None:
    limit = param.max_bytes if param.max_bytes > 0 else DEFAULT_MAX_STRING_BYTES
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ParamError(param.name, "must be valid UTF-8") from None
    if size > limit:
        raise ParamError(param.name, "is too long")
    if any(unicodedata.category(char) == "Cc" and char not in "\n\t" for char in value):
        raise ParamError(param.name, "must not contain control characters")
    if param.enum and value not in param.enum:
        raise ParamError(param.name, "must be one of: " + ", ".join(param.enum))


def _validate_path(param: Param, value: str, catch_all: bool) -> None:
    if any(char in value for char in "\\?#\n\t"):
        raise ParamError(param.name, "contains characters not allowed in a path")
    if catch_all:
        if any(segment in {"", ".", ".."} for segment in value.split("/")):
            raise ParamError(param.name, "is not a valid path")
        return
    if "/" in value or value in {".", ".."}:
        raise ParamError(param.name, "must be a single path segment")


def _render_path(route: str, values: Mapping[str, str]) -> str:
    segments = route.split("/")
    for index, segment in enumerate(segments):
        if not segment:
            continue
        if segment[0] == ":":
            key = segment[1:]
            if key not in values:
                raise ValueError(f"route parameter {key!r} has no declared value")
            segments[index] = quote(values[key], safe="-._~+")
        elif segment[0] == "*":
            key = segment[1:]
            if key not in values:
                raise ValueError(f"route parameter {key!r} has no declared value")
            segments[index] = "/".join(quote(part, safe="-._~+") for part in values[key].split("/"))
    return "/".join(segments)


def _assign_body(body: dict[str, Any], key: str, value: Any) -> None:
    parts = key.split(".")
    cursor = body
    for part in parts[:-1]:
        if not part:
            raise ValueError(f"body field {key!r} has an empty path segment")
        existing = cursor.get(part)
        if existing is None and part not in cursor:
            next_object: dict[str, Any] = {}
            cursor[part] = next_object
            cursor = next_object
        elif isinstance(existing, dict):
            cursor = existing
        else:
            raise ValueError(f"body field {key!r} conflicts with another field")
    if not parts[-1]:
        raise ValueError(f"body field {key!r} has an empty path segment")
    cursor[parts[-1]] = value


def _query_value(value: Any) -> str:
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is float:
        text = format(Decimal(repr(value)), "f")
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text
    return str(value)


def _marshal_body(body: Mapping[str, Any]) -> bytes:
    # encoding/json escapes HTML-sensitive bytes; preserve that wire behavior.
    text = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    text = text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    text = text.replace("\u2028", r"\u2028").replace("\u2029", r"\u2029")
    return text.encode("utf-8")
