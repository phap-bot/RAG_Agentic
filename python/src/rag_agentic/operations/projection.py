"""Project only declared, bounded fields from operation responses."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from rag_agentic.operations.contracts import Field, Projected, Result


MAX_PROJECTED_STRING_RUNES = 2_000
DEFAULT_MAX_LIST_ITEMS = 100
DEFAULT_MAX_RESULT_ITEMS = 50


def project_response(body: bytes | str, result: Result) -> Projected:
    """Extract an operation's declared response fields and report truncation."""
    try:
        text = body.decode("utf-8", errors="replace") if isinstance(body, bytes) else body
        decoder = json.JSONDecoder(parse_constant=_reject_non_json_number)
        source = text.lstrip()
        document, _ = decoder.raw_decode(source)
    except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"response is not JSON: {exc}") from exc

    projected = Projected()
    if result.meta and isinstance(document, dict):
        projected.meta, projected.truncated = _project_object(document, result.meta)

    root, present = _lookup(document, result.root)
    if not present or root is None:
        projected.data = [] if result.list_result else {}
        return projected

    if not result.list_result:
        if not isinstance(root, dict):
            raise ValueError(f"response {result.root!r} is not an object")
        projected.data, truncated = _project_object(root, result.fields)
        projected.truncated = projected.truncated or truncated
        return projected

    if not isinstance(root, list):
        raise ValueError(f"response {result.root!r} is not a list")
    limit = result.max_items if result.max_items > 0 else DEFAULT_MAX_RESULT_ITEMS
    items = root[:limit]
    projected.truncated = projected.truncated or len(root) > limit
    rows: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            row, truncated = _project_object(item, result.fields)
            rows.append(row)
            projected.truncated = projected.truncated or truncated
    projected.data = rows
    return projected


def _project_object(obj: Mapping[str, Any], fields: Sequence[Field]) -> tuple[dict[str, Any], bool]:
    output: dict[str, Any] = {}
    truncated = False
    for field_spec in fields:
        value, present = _lookup(obj, field_spec.source)
        if present and field_spec.map_key:
            if not isinstance(value, dict):
                continue
            value, present = value.get(field_spec.map_key), field_spec.map_key in value
        if not present:
            continue
        if field_spec.items:
            value, was_truncated = _project_items(value, field_spec.items)
            output[field_spec.output_key] = value
            truncated = truncated or was_truncated
            continue
        limit = field_spec.max_runes if field_spec.max_runes > 0 else MAX_PROJECTED_STRING_RUNES
        bounded, was_truncated = _bound_value(value, limit)
        truncated = truncated or was_truncated
        if bounded is not None:
            output[field_spec.output_key] = bounded
    return output, truncated


def _project_items(value: Any, fields: Sequence[Field]) -> tuple[list[Any], bool]:
    items = value if isinstance(value, list) else []
    output: list[dict[str, Any]] = []
    truncated = len(items) > DEFAULT_MAX_LIST_ITEMS
    for item in items:
        if len(output) == DEFAULT_MAX_LIST_ITEMS:
            break
        if isinstance(item, dict):
            row, was_truncated = _project_object(item, fields)
            output.append(row)
            truncated = truncated or was_truncated
    return output, truncated


def _lookup(document: Any, path: str) -> tuple[Any, bool]:
    if not path:
        return document, True
    value = document
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return None, False
        value = value[key]
    return value, True


def _bound_value(value: Any, max_runes: int) -> tuple[Any, bool]:
    if isinstance(value, str):
        return _truncate_runes(value, max_runes), len(value) > max_runes
    if isinstance(value, list):
        output: list[Any] = []
        truncated = len(value) > DEFAULT_MAX_LIST_ITEMS
        for item in value:
            if len(output) == DEFAULT_MAX_LIST_ITEMS:
                break
            if isinstance(item, str):
                output.append(_truncate_runes(item, max_runes))
                truncated = truncated or len(item) > max_runes
            elif isinstance(item, bool) or isinstance(item, (int, float)):
                output.append(item)
        return output, truncated
    if isinstance(value, dict) or value is None:
        return None, False
    return value, False


def _truncate_runes(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    return value[:limit] + "…"


def _reject_non_json_number(value: str) -> None:
    raise ValueError(f"invalid number {value}")
