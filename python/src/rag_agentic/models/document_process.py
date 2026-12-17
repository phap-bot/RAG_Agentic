"""Wire contract for Go's ``types.DocumentProcessPayload`` task."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

_UINT64_MAX = (1 << 64) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


@dataclass(frozen=True, slots=True)
class DocumentProcessPayload:
    """Fields carried by a queued permanent-knowledge parsing task."""

    request_id: str = ""
    tenant_id: int = 0
    knowledge_id: str = ""
    knowledge_base_id: str = ""
    file_path: str = ""
    file_name: str = ""
    file_type: str = ""
    url: str = ""
    file_url: str = ""
    passages: tuple[str, ...] | list[str] | None = None
    enable_multimodel: bool = False
    enable_question_generation: bool = False
    question_count: int = 0
    language: str = ""
    attempt: int = 0
    lf_trace_id: str = ""
    lf_parent_obs_id: str = ""
    lf_traceparent: str = ""
    lf_user_id: str = ""
    lf_session_id: str = ""

    @classmethod
    def from_json(cls, raw: bytes | str) -> DocumentProcessPayload:
        """Decode the Go task JSON, including its zero-value/null behavior."""
        try:
            source = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
            value = _normalize_json_strings(
                json.loads(source, parse_constant=_reject_json_constant)
            )
        except (ValueError, TypeError) as error:
            raise ValueError(f"invalid document process payload: {error}") from error
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ValueError("invalid document process payload: expected a JSON object")

        strings = {
            "request_id": "request_id",
            "knowledge_id": "knowledge_id",
            "knowledge_base_id": "knowledge_base_id",
            "file_path": "file_path",
            "file_name": "file_name",
            "file_type": "file_type",
            "url": "url",
            "file_url": "file_url",
            "language": "language",
            "lf_trace_id": "lf_trace_id",
            "lf_parent_obs_id": "lf_parent_obs_id",
            "lf_traceparent": "lf_traceparent",
            "lf_user_id": "lf_user_id",
            "lf_session_id": "lf_session_id",
        }
        decoded: dict[str, Any] = {
            attribute: _string_field(value, key, attribute)
            for key, attribute in strings.items()
        }
        decoded["tenant_id"] = _integer_field(
            value, "tenant_id", "tenant_id", minimum=0, maximum=_UINT64_MAX
        )
        decoded["question_count"] = _integer_field(
            value, "question_count", "question_count", minimum=_INT64_MIN, maximum=_INT64_MAX
        )
        decoded["attempt"] = _integer_field(
            value, "attempt", "attempt", minimum=_INT64_MIN, maximum=_INT64_MAX
        )
        decoded["enable_multimodel"] = _bool_field(
            value, "enable_multimodel", "enable_multimodel"
        )
        decoded["enable_question_generation"] = _bool_field(
            value, "enable_question_generation", "enable_question_generation"
        )
        decoded["passages"] = _string_list_field(value, "passages", "passages")
        return cls(**decoded)

    def to_json(self) -> bytes:
        """Encode fields using the Go JSON names and ``omitempty`` rules."""
        payload: dict[str, Any] = {}
        for key, value in (
            ("lf_trace_id", self.lf_trace_id),
            ("lf_parent_obs_id", self.lf_parent_obs_id),
            ("lf_traceparent", self.lf_traceparent),
            ("lf_user_id", self.lf_user_id),
            ("lf_session_id", self.lf_session_id),
        ):
            string = _require_string(value, key)
            if string:
                payload[key] = string

        payload.update({
            "request_id": _require_string(self.request_id, "request_id"),
            "tenant_id": _require_uint64(self.tenant_id, "tenant_id"),
            "knowledge_id": _require_string(self.knowledge_id, "knowledge_id"),
            "knowledge_base_id": _require_string(
                self.knowledge_base_id, "knowledge_base_id"
            ),
        })
        optional_strings = (
            ("file_path", self.file_path),
            ("file_name", self.file_name),
            ("file_type", self.file_type),
            ("url", self.url),
            ("file_url", self.file_url),
        )
        for key, value in optional_strings:
            value = _require_string(value, key)
            if value:
                payload[key] = value

        passages = _require_string_list(self.passages, "passages")
        if passages:
            payload["passages"] = passages
        if type(self.enable_multimodel) is not bool:
            raise TypeError("enable_multimodel must be a boolean")
        if type(self.enable_question_generation) is not bool:
            raise TypeError("enable_question_generation must be a boolean")
        payload["enable_multimodel"] = self.enable_multimodel
        payload["enable_question_generation"] = self.enable_question_generation

        question_count = _require_int(self.question_count, "question_count")
        if question_count:
            payload["question_count"] = question_count
        language = _require_string(self.language, "language")
        if language:
            payload["language"] = language
        attempt = _require_int(self.attempt, "attempt")
        if attempt:
            payload["attempt"] = attempt
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        for character, escaped in (
            ("&", r"\u0026"),
            ("<", r"\u003c"),
            (">", r"\u003e"),
            ("\u2028", r"\u2028"),
            ("\u2029", r"\u2029"),
        ):
            encoded = encoded.replace(character, escaped)
        return encoded.encode("utf-8")


def _lookup(payload: dict[str, Any], key: str) -> tuple[bool, Any]:
    folded = key.casefold()
    found = False
    selected: Any = None
    for candidate, value in payload.items():
        if isinstance(candidate, str) and candidate.casefold() == folded:
            found = True
            selected = value
    return found, selected


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant: {value}")


def _normalize_json_strings(value: Any) -> Any:
    if isinstance(value, str):
        return _normalize_string(value)
    if isinstance(value, list):
        return [_normalize_json_strings(item) for item in value]
    if isinstance(value, dict):
        return {
            _normalize_string(key): _normalize_json_strings(item)
            for key, item in value.items()
        }
    return value


def _normalize_string(value: str) -> str:
    """Combine valid surrogate pairs and replace isolated surrogates like Go JSON."""
    normalized: list[str] = []
    index = 0
    while index < len(value):
        codepoint = ord(value[index])
        if 0xD800 <= codepoint <= 0xDBFF:
            if index + 1 < len(value):
                low = ord(value[index + 1])
                if 0xDC00 <= low <= 0xDFFF:
                    normalized.append(
                        chr(0x10000 + ((codepoint - 0xD800) << 10) + low - 0xDC00)
                    )
                    index += 2
                    continue
            normalized.append("\ufffd")
        elif 0xDC00 <= codepoint <= 0xDFFF:
            normalized.append("\ufffd")
        else:
            normalized.append(value[index])
        index += 1
    return "".join(normalized)


def _string_field(payload: dict[str, Any], key: str, field: str) -> str:
    present, value = _lookup(payload, key)
    if not present or value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"invalid document process payload: {field} must be a string")
    return value


def _integer_field(
    payload: dict[str, Any], key: str, field: str, *, minimum: int, maximum: int
) -> int:
    present, value = _lookup(payload, key)
    if not present or value is None:
        return 0
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid document process payload: {field} must be an integer")
    return value


def _bool_field(payload: dict[str, Any], key: str, field: str) -> bool:
    present, value = _lookup(payload, key)
    if not present or value is None:
        return False
    if type(value) is not bool:
        raise ValueError(f"invalid document process payload: {field} must be a boolean")
    return value


def _string_list_field(
    payload: dict[str, Any], key: str, field: str
) -> tuple[str, ...] | None:
    present, value = _lookup(payload, key)
    if not present or value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"invalid document process payload: {field} must be a string list")
    return tuple(value)


def _require_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return _normalize_string(value)


def _require_int(value: Any, field: str) -> int:
    if type(value) is not int or not _INT64_MIN <= value <= _INT64_MAX:
        raise TypeError(f"{field} must be a signed 64-bit integer")
    return value


def _require_uint64(value: Any, field: str) -> int:
    if type(value) is not int or not 0 <= value <= _UINT64_MAX:
        raise TypeError(f"{field} must be an unsigned 64-bit integer")
    return value


def _require_string_list(
    value: tuple[str, ...] | list[str] | None, field: str
) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, (tuple, list)) or any(
        not isinstance(item, str) for item in value
    ):
        raise TypeError(f"{field} must be a string list or None")
    return list(value)


__all__ = ["DocumentProcessPayload"]
