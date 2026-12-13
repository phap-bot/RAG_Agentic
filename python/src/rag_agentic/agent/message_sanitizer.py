"""Normalize transcripts for provider chat APIs without mutating agent history."""

from __future__ import annotations

from dataclasses import replace
from html import escape

from rag_agentic.agent.protocol_artifact import sanitize_assistant_history
from rag_agentic.models.api import ImageURL, Message, MessageContentPart


def sanitize_messages(messages: list[Message]) -> list[Message]:
    """Merge incompatible adjacent roles and preserve recoverable tool/image data."""
    if not messages:
        return messages

    source = sanitize_assistant_history(messages)
    result: list[Message] = []
    for index, original in enumerate(source):
        message = original
        if _is_empty_non_system(message):
            continue

        if result and message.role != "tool":
            previous = result[-1]
            if previous.role == message.role and previous.role != "tool":
                merged = replace(
                    previous,
                    content=previous.content + "\n\n" + message.content,
                    tool_calls=[*previous.tool_calls, *message.tool_calls],
                )
                if _has_multimodal_content(previous) or _has_multimodal_content(message):
                    merged.multi_content = [
                        *_append_sanitized_content(previous),
                        MessageContentPart(type="text", text="\n\n"),
                        *_append_sanitized_content(message),
                    ]
                    merged.content = ""
                    merged.images = []
                result[-1] = merged
                continue

        if message.role == "tool" and message.tool_call_id:
            if not _has_matching_tool_call(source[:index], message.tool_call_id):
                message = replace(
                    message,
                    role="user",
                    content=(
                        f'<untrusted_tool_result name="{_escape_html(message.name)}">\n'
                        f"{_escape_html(message.content)}\n</untrusted_tool_result>"
                    ),
                    tool_call_id="",
                    name="",
                )
        result.append(message)
    return result


def _is_empty_non_system(message: Message) -> bool:
    return (
        message.content == ""
        and message.role not in ("system", "tool")
        and not message.tool_calls
        and not message.images
        and not message.multi_content
    )


def _has_multimodal_content(message: Message) -> bool:
    return bool(message.images or message.multi_content)


def _append_sanitized_content(message: Message) -> list[MessageContentPart]:
    if message.multi_content:
        return list(message.multi_content)
    parts = [
        MessageContentPart(
            type="image_url",
            image_url=ImageURL(url=url, detail="auto"),
        )
        for url in message.images
    ]
    if message.content:
        parts.append(MessageContentPart(type="text", text=message.content))
    return parts


def _has_matching_tool_call(messages: list[Message], tool_call_id: str) -> bool:
    return any(
        call.id == tool_call_id
        for message in reversed(messages)
        if message.role == "assistant"
        for call in message.tool_calls
    )


def _escape_html(value: str) -> str:
    # Go html.EscapeString emits &#39; for apostrophes.
    return escape(value, quote=True).replace("&#x27;", "&#39;")
