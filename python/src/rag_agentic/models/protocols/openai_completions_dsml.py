"""DSML tool-call recovery for OpenAI-compatible DeepSeek responses.

Ported from Tencent/WeKnora's
``internal/models/api/openaicompletions/dsml.go`` (see the repository LICENSE).
"""

from __future__ import annotations

import json
import re
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any

from rag_agentic.models.api import FunctionCall, LLMToolCall, Options

_DSML_MARKERS = ("<｜DSML｜", "<|DSML|", "<｜｜DSML", "<||DSML")
_DSML_BAR = r"(?:\s*[｜|]){1,2}\s*"
_DSML_ENVELOPE = r"(?:function_calls|calls)"
_DSML_INVOKE_RE = re.compile(
    r"<" + _DSML_BAR + r"DSML" + _DSML_BAR + r"invoke\s+name\s*=\s*\"([^\"]+)\"\s*>(.*?)</"
    + _DSML_BAR + r"DSML" + _DSML_BAR + r"invoke\s*>",
    re.DOTALL,
)
_DSML_PARAMETER_RE = re.compile(
    r"<" + _DSML_BAR + r"DSML" + _DSML_BAR + r"parameter\s+name\s*=\s*\"([^\"]+)\""
    + r"(?:\s+string\s*=\s*\"(true|false)\")?\s*>(.*?)</" + _DSML_BAR + r"DSML" + _DSML_BAR
    + r"parameter\s*>",
    re.DOTALL,
)
_DSML_BLOCK_RE = re.compile(
    r"^<" + _DSML_BAR + r"DSML" + _DSML_BAR + _DSML_ENVELOPE + r"\s*>(.*?)</" + _DSML_BAR + r"DSML"
    + _DSML_BAR + _DSML_ENVELOPE + r"\s*>\s*$",
    re.DOTALL,
)


def _index_dsml(value: str) -> int:
    indexes = [index for marker in _DSML_MARKERS if (index := value.find(marker)) >= 0]
    return min(indexes, default=-1)


def _partial_marker_start(value: str) -> int:
    index = value.rfind("<")
    if index < 0:
        return -1
    tail = value[index:]
    return index if any(len(tail) < len(marker) and marker.startswith(tail) for marker in _DSML_MARKERS) else -1


def _dsml_json(value: Any) -> str:
    """Compact JSON with Go map-key ordering and lossless Decimal numbers."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, str):
        encoded = json.dumps(value, ensure_ascii=False)
        for character, escaped in (
            ("<", r"\u003c"),
            (">", r"\u003e"),
            ("&", r"\u0026"),
            ("\u2028", r"\u2028"),
            ("\u2029", r"\u2029"),
        ):
            encoded = encoded.replace(character, escaped)
        return encoded
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Decimal):
        return str(value).replace("E", "e")
    if isinstance(value, list):
        return "[" + ",".join(_dsml_json(item) for item in value) + "]"
    if isinstance(value, dict):
        members = (f"{_dsml_json(key)}:{_dsml_json(item)}" for key, item in sorted(value.items()))
        return "{" + ",".join(members) + "}"
    raise TypeError(f"unsupported DSML JSON value: {type(value).__name__}")


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"invalid JSON constant {token}")


def _dsml_parameter_value(raw: str, string_attribute: str) -> tuple[Any, bool]:
    if string_attribute == "true":
        return raw, True
    try:
        parsed = json.loads(
            raw.strip(),
            parse_float=Decimal,
            parse_int=int,
            parse_constant=_reject_json_constant,
        )
        return parsed, True
    except (json.JSONDecodeError, ValueError, InvalidOperation):
        return (raw, string_attribute == "")


def extract_dsml_tool_calls(content: str, options: Options | None) -> tuple[str, list[LLMToolCall]]:
    """Recover a complete trailing DSML tool-call block conservatively."""
    if options is None or not options.tools or options.tool_choice == "none":
        return content, []
    start = _index_dsml(content)
    if start < 0:
        return content, []
    prefix = content[:start]
    line_start = prefix.rfind("\n") + 1
    if (
        prefix[line_start:].strip() != ""
        or prefix[line_start:].startswith(("    ", "\t"))
        or "`" in prefix
        or "~~~" in prefix
    ):
        return content, []
    block_match = _DSML_BLOCK_RE.fullmatch(content[start:])
    if block_match is None:
        return content, []

    allowed: set[str] = set()
    for tool in options.tools:
        if tool.type not in ("", "function"):
            continue
        name = tool.function.name
        if options.tool_choice in ("", "auto", "required", name):
            allowed.add(name)

    inner = block_match.group(1)
    calls: list[LLMToolCall] = []
    consumed = 0
    for match in _DSML_INVOKE_RE.finditer(inner):
        name, body = match.group(1), match.group(2)
        if inner[consumed : match.start()].strip() or name not in allowed:
            return content, []
        args: dict[str, Any] = {}
        param_end = 0
        for parameter in _DSML_PARAMETER_RE.finditer(body):
            key, string_attribute, raw_value = parameter.groups()
            if body[param_end : parameter.start()].strip() or key in args:
                return content, []
            value, ok = _dsml_parameter_value(raw_value, string_attribute or "")
            if not ok:
                return content, []
            args[key] = value
            param_end = parameter.end()
        if body[param_end:].strip():
            return content, []
        calls.append(
            LLMToolCall(
                id="call_dsml_" + uuid.uuid4().hex[:24],
                type="function",
                function=FunctionCall(name=name, arguments=_dsml_json(args)),
            )
        )
        consumed = match.end()

    if (
        not calls
        or inner[consumed:].strip()
        or (options.parallel_tool_calls is False and len(calls) > 1)
    ):
        return content, []
    return prefix, calls


class DSMLFilter:
    """Hold potential DSML tool-call markup back from streamed user output."""

    def __init__(self, options: Options | None):
        self.options = options
        self._prefix = ""
        self._held = ""
        self._capturing = False

    def feed(self, chunk: str) -> str:
        if self.options is None or not self.options.tools or self.options.tool_choice == "none":
            return chunk
        if not chunk:
            return ""
        if self._capturing:
            self._held += chunk
            return ""
        buffer = self._held + chunk
        self._held = ""
        shown = buffer
        index = _index_dsml(buffer)
        if index >= 0:
            self._capturing = True
            self._held = buffer[index:]
            shown = buffer[:index]
        else:
            cut = _partial_marker_start(buffer)
            if cut >= 0:
                self._held = buffer[cut:]
                shown = buffer[:cut]
        self._prefix += shown
        return shown

    def flush(self, *, recover_calls: bool) -> tuple[str, list[LLMToolCall]]:
        prefix, held = self._prefix, self._held
        self._prefix = self._held = ""
        self._capturing = False
        if not held or not recover_calls:
            return held, []
        rest, calls = extract_dsml_tool_calls(prefix + held, self.options)
        return rest[len(prefix) :], calls
