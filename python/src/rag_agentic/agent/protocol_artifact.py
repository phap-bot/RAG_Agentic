"""Detect provider protocol fragments emitted as assistant answer text."""

from __future__ import annotations

from dataclasses import replace
import re


_PROTOCOL_ARTIFACT = re.compile(
    r"(?s)^\s*(?:openai[_＿]reasoning\s*[:：]\s*[A-Za-z0-9+/_=-]{64,}|"
    r"authorized\s*=\s*(?:true|false))\s*</arg_value:[a-fA-F0-9]{6,32}>\s*$"
)
_ORPHAN_PROTOCOL_CLOSER = re.compile(
    r"^\s*(?:</(?:tool_calls|tool_call|arg_key|arg_value):[a-fA-F0-9]{6,32}>\s*)+$"
)
_SUSPICIOUS_PREFIXES = (
    "openai_reasoning",
    "openai＿reasoning",
    "authorized",
    "</tool_calls:",
    "</tool_call:",
    "</arg_key:",
    "</arg_value:",
)


class ProtocolArtifactError(RuntimeError):
    """A response contains only an internal provider protocol fragment."""


def is_protocol_artifact(text: str) -> bool:
    return bool(_PROTOCOL_ARTIFACT.fullmatch(text) or _ORPHAN_PROTOCOL_CLOSER.fullmatch(text))


class ProtocolAnswerGuard:
    """Delay likely protocol prefixes until the stream proves them harmless."""

    def __init__(self) -> None:
        self._pending = ""
        self._passed = False

    def feed(self, text: str) -> str:
        if self._passed:
            return text
        self._pending += text
        trimmed = self._pending.strip()
        if any(prefix.startswith(trimmed) or trimmed.startswith(prefix) for prefix in _SUSPICIOUS_PREFIXES):
            return ""
        self._passed = True
        output, self._pending = self._pending, ""
        return output

    def flush(self) -> str:
        output, self._pending = self._pending, ""
        if is_protocol_artifact(output):
            raise ProtocolArtifactError("model returned internal protocol data instead of an answer")
        return output


def sanitize_assistant_history(messages):
    """Replace complete protocol-artifact lines in assistant history only."""
    sanitized = []
    for message in messages:
        if message.role != "assistant":
            sanitized.append(message)
            continue
        lines = message.content.split("\n")
        cleaned = "\n".join(
            "[Prior assistant output contained invalid provider protocol data; it was not a completed answer.]"
            if is_protocol_artifact(line)
            else line
            for line in lines
        )
        sanitized.append(replace(message, content=cleaned) if cleaned != message.content else message)
    return sanitized
