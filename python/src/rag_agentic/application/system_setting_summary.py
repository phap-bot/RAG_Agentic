"""Assistant-safe projections of registered platform system settings."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from rag_agentic.application.system_setting_registry import (
    SYSTEM_SETTING_REGISTRY,
    encode_setting_value,
)


MAX_SUMMARY_VALUE_BYTES = 4096


def summarize_system_settings(
    rows: Sequence[Mapping[str, object] | None], key: str = ""
) -> list[dict[str, object]]:
    """Project registered settings while hiding secrets and unsafe values."""
    result: list[dict[str, object]] = []
    for row in rows:
        if row is None:
            continue
        setting_key = row.get("key")
        if not isinstance(setting_key, str) or (key and setting_key != key):
            continue
        spec = SYSTEM_SETTING_REGISTRY.get(setting_key)
        if spec is None:
            continue
        item: dict[str, object] = {
            "key": setting_key,
            "value_hidden": True,
            "value_type": spec.value_type,
            "category": spec.category,
            "description": spec.description,
            "requires_restart": spec.requires_restart,
        }
        if spec.enum:
            item["enum"] = list(spec.enum)
        if row.get("is_secret", False):
            result.append(item)
            continue

        try:
            value = _summary_value(spec.value_type, row.get("value"))
            encoded = _marshal_json(value)
        except (TypeError, ValueError, OverflowError):
            result.append(item)
            continue
        if len(encoded.encode("utf-8")) <= MAX_SUMMARY_VALUE_BYTES:
            item["value_json"] = encoded
            item["value_hidden"] = False
        result.append(item)
    return result


def _summary_value(value_type: str, value: object) -> object:
    # The Go summary decoder uses json.Number.Int64 for numbers. Unlike the
    # update endpoint, that rejects 1.0 because its JSON token isn't an integer.
    if value_type == "int" and type(value) is not int:
        raise ValueError("summary integer must be a JSON integer")
    return encode_setting_value(value_type, value)


def _marshal_json(value: object) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Match encoding/json's default HTML-safe escaping for summary values.
    return (
        encoded.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


__all__ = ["MAX_SUMMARY_VALUE_BYTES", "summarize_system_settings"]
