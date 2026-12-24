"""Stable transcript and fallback archive formatting for compaction."""

from __future__ import annotations

import json

from rag_agentic.agent.token import Estimator
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import Message, ToolCall


TOOL_RESULT_MAX_CHARS = 2_000
TEXT_MAX_CHARS = 4_000
TOOL_ARGS_MAX_CHARS = 400
ARCHIVE_TEXT_MAX_CHARS = 500


def join_non_empty(*parts: str) -> str:
    return "\n\n".join(part for part in parts if _trim_go_space(part))


def serialize_conversation(messages: list[Message]) -> str:
    """Render conversation turns as a transcript for summarizer input."""
    parts: list[str] = []
    for message in messages:
        text = message_text(message)
        if message.role == "system":
            continue
        if message.role == "user":
            content = truncate_text(text, TEXT_MAX_CHARS)
            if content:
                parts.append(f"[User]: {content}")
        elif message.role == "assistant":
            if message.reasoning_content:
                parts.append(
                    "[Assistant thinking]: "
                    + truncate_text(message.reasoning_content, TEXT_MAX_CHARS)
                )
            if text:
                parts.append(f"[Assistant]: {truncate_text(text, TEXT_MAX_CHARS)}")
            calls = serialize_tool_calls(message.tool_calls)
            if calls:
                parts.append(f"[Assistant tool calls]: {calls}")
        elif message.role == "tool":
            content = truncate_text(text, TOOL_RESULT_MAX_CHARS)
            if content:
                parts.append(f"[Tool result {message.name}]: {content}")
    return "\n\n".join(parts)


def serialize_tool_calls(calls: list[ToolCall]) -> str:
    return "; ".join(
        f"{call.function.name}({render_tool_args(call.function.arguments)})"
        for call in calls
    )


def render_tool_args(arguments: str) -> str:
    """Render JSON object arguments as sorted key/value pairs."""
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return truncate_text(arguments, TOOL_ARGS_MAX_CHARS)
    if not isinstance(parsed, dict):
        return truncate_text(arguments, TOOL_ARGS_MAX_CHARS)

    pairs = []
    for key in sorted(parsed):
        encoded = json.dumps(parsed[key], ensure_ascii=False, separators=(",", ":"))
        # encoding/json escapes HTML-sensitive characters by default.
        encoded = (
            encoded.replace("&", "\\u0026")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
        )
        encoded = encoded.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        pairs.append(f"{key}={truncate_text(encoded, TOOL_ARGS_MAX_CHARS)}")
    return ", ".join(pairs)


def truncate_text(text: str, max_chars: int) -> str:
    text = _trim_go_space(text)
    if len(text) <= max_chars:
        return text
    return (
        f"{text[:max_chars]}\n\n[... {len(text) - max_chars} more characters truncated]"
    )


def raw_archive(
    messages: list[Message], budget: int, estimator: Estimator | None
) -> str:
    """Build a bounded, lossy archive when LLM summarization is unavailable."""
    lines = [line for message in messages if (line := archive_line(message))]
    kept = len(lines)
    if budget > 0 and estimator is not None:
        used = 0
        for index in range(len(lines) - 1, -1, -1):
            used += estimator.estimate_string(lines[index])
            if used > budget and index < len(lines) - 1:
                kept = len(lines) - 1 - index
                break

    output = "Raw conversation archive (LLM summarization unavailable):\n\n"
    omitted = len(lines) - kept
    if omitted:
        output += f"[{omitted} earlier messages omitted]\n"
    return output + "".join(lines[len(lines) - kept :])


def archive_line(message: Message) -> str:
    text = message_text(message)
    if message.role == "user":
        return f"- User: {truncate_text(text, ARCHIVE_TEXT_MAX_CHARS)}\n"
    if message.role == "assistant":
        calls = serialize_tool_calls(message.tool_calls)
        if calls:
            return f"- Assistant [{calls}]: {truncate_text(text, ARCHIVE_TEXT_MAX_CHARS)}\n"
        return f"- Assistant: {truncate_text(text, ARCHIVE_TEXT_MAX_CHARS)}\n"
    if message.role == "tool":
        return (
            f"- Tool[{message.name}]: {truncate_text(text, ARCHIVE_TEXT_MAX_CHARS)}\n"
        )
    return ""


def message_text(message: Message) -> str:
    """Prefer multipart text because sanitization may clear legacy content."""
    if not message.multi_content:
        return message.content
    return "".join(part.text for part in message.multi_content if part.type == "text")
