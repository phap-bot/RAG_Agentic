"""OpenAI Chat Completions protocol behavior shared by compatible vendors.

Thinking request mapping is ported from Tencent/WeKnora's
``internal/models/api/openaicompletions/request.go`` and
``internal/models/api/compat_settings.go`` (see the repository LICENSE).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from rag_agentic.models.api import (
    REASONING_OFF,
    Message,
    Options,
    StorageImageReader,
    ThinkingLevelMap,
    neutralize_message_special_tokens,
    resolve_image_url_for_llm,
    reasoning_effort_enabled,
    reasoning_effort_graded,
)

THINKING_FORMAT_NONE = "none"
THINKING_FORMAT_OPENAI = "openai"
THINKING_FORMAT_THINKING_TYPE = "thinking-type"
THINKING_FORMAT_ENABLE_THINKING = "enable-thinking"
THINKING_FORMAT_CHAT_TEMPLATE_KWARGS = "chat-template-kwargs"
THINKING_FORMAT_OPENROUTER = "openrouter"


@dataclass
class ThinkingSettings:
    """Resolved vendor settings consumed by the thinking request mapper."""

    format: str = THINKING_FORMAT_NONE
    thinking_enabled_value: str = ""
    thinking_always_send: bool = False
    thinking_disable_on_non_stream: bool = False
    thinking_budget_field: str = ""
    thinking_budget_excludes_effort: bool = False
    reasoning_effort_field: str = ""
    supports_reasoning_effort: bool = False


@dataclass
class MessageSettings:
    """Resolved settings that affect Chat Completions message conversion."""

    supports_developer_role: bool = False
    supports_multi_content: bool = True
    replay_reasoning_content: bool = True
    thinking_format: str = THINKING_FORMAT_NONE
    tool_call_extra_fields: Sequence[str] = ()


def _wire_part(part_type: str, *, text: str = "", image_url: dict[str, Any] | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {"type": part_type}
    if text != "":
        part["text"] = text
    if image_url is not None:
        part["image_url"] = image_url
    return part


def _content_parts(parts: list[dict[str, Any]], supports_multi_content: bool) -> str | list[dict[str, Any]]:
    if supports_multi_content:
        return parts
    return "\n".join(part["text"] for part in parts if part["type"] == "text" and part.get("text", "") != "")


def _metadata_value_is_empty_raw(value: Any) -> bool:
    return isinstance(value, (bytes, bytearray)) and len(value) == 0


def convert_messages(
    messages: Sequence[Message],
    settings: MessageSettings,
    *,
    reasoning: bool = False,
    image_resolver: StorageImageReader | None = None,
) -> list[dict[str, Any]]:
    """Map protocol-neutral messages to OpenAI Chat Completions wire objects."""
    instruction_role = "developer" if reasoning and settings.supports_developer_role else "system"
    converted: list[dict[str, Any]] = []

    for original in messages:
        message = neutralize_message_special_tokens(original)
        wire: dict[str, Any] = {"role": instruction_role if message.role == "system" else message.role}

        if message.multi_content:
            parts: list[dict[str, Any]] = []
            for part in message.multi_content:
                if part.type == "text":
                    parts.append(_wire_part("text", text=part.text))
                elif part.type == "image_url" and part.image_url is not None:
                    image: dict[str, Any] = {"url": resolve_image_url_for_llm(part.image_url.url, image_resolver)}
                    if part.image_url.detail != "":
                        image["detail"] = part.image_url.detail
                    parts.append(_wire_part("image_url", image_url=image))
            wire["content"] = _content_parts(parts, settings.supports_multi_content)
        elif message.images and message.role == "user":
            parts = []
            for image_url in message.images:
                parts.append(
                    _wire_part(
                        "image_url",
                        image_url={"url": resolve_image_url_for_llm(image_url, image_resolver)},
                    )
                )
            parts.append(_wire_part("text", text=message.content))
            wire["content"] = _content_parts(parts, settings.supports_multi_content)
        else:
            # The Go wire struct stores Content as an interface: a present
            # empty string is serialized, including on assistant tool turns.
            wire["content"] = message.content

        if message.tool_calls:
            calls: list[dict[str, Any]] = []
            for call in message.tool_calls:
                wire_call: dict[str, Any] = {"type": call.type or "function", "function": {
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }}
                if call.id != "":
                    wire_call["id"] = call.id
                for key in settings.tool_call_extra_fields:
                    if key in call.provider_metadata and not _metadata_value_is_empty_raw(call.provider_metadata[key]):
                        wire_call[key] = call.provider_metadata[key]
                calls.append(wire_call)
            wire["tool_calls"] = calls

        if message.role == "tool":
            if message.tool_call_id != "":
                wire["tool_call_id"] = message.tool_call_id
            if message.name != "":
                wire["name"] = message.name

        if message.role == "assistant":
            if settings.replay_reasoning_content and message.reasoning_content != "":
                wire["reasoning_content"] = message.reasoning_content
            if (
                settings.thinking_format == THINKING_FORMAT_OPENROUTER
                and "reasoning_details" in message.reasoning_metadata
                and not _metadata_value_is_empty_raw(message.reasoning_metadata["reasoning_details"])
            ):
                wire["reasoning_details"] = message.reasoning_metadata["reasoning_details"]

        converted.append(wire)

    return converted


def apply_thinking(
    body: dict[str, Any],
    options: Options | None,
    settings: ThinkingSettings,
    levels: ThinkingLevelMap,
    stream: bool,
) -> None:
    """Add the configured vendor dialect for requested reasoning to body."""
    if settings.format in (THINKING_FORMAT_NONE, ""):
        return

    level, requested = options.reasoning() if options is not None else ("", False)
    if not requested:
        if not settings.thinking_always_send:
            return
        level = REASONING_OFF

    if reasoning_effort_graded(level):
        level = levels.clamp(level)

    enabled = reasoning_effort_enabled(level)
    if enabled and settings.thinking_disable_on_non_stream and not stream:
        enabled = False
    if not enabled and not levels.supports(REASONING_OFF):
        # An always-on reasoning model rejects an explicit request to disable it.
        return

    effort = ""
    if enabled and reasoning_effort_graded(level) and settings.supports_reasoning_effort:
        effort = levels.value(level)

    effort_field = settings.reasoning_effort_field or "reasoning_effort"
    budget = 0
    if enabled and options is not None and settings.thinking_budget_field:
        budget = options.thinking_budget_tokens
    if effort and settings.thinking_budget_excludes_effort:
        budget = 0
    if budget > 0:
        body[settings.thinking_budget_field] = budget

    if settings.format == THINKING_FORMAT_OPENAI:
        if enabled:
            if effort:
                body[effort_field] = effort
        else:
            off_value = levels.values.get(REASONING_OFF)
            if off_value:
                body[effort_field] = off_value
    elif settings.format == THINKING_FORMAT_THINKING_TYPE:
        if enabled:
            body["thinking"] = {"type": settings.thinking_enabled_value or "enabled"}
            if effort:
                body[effort_field] = effort
        else:
            body["thinking"] = {"type": "disabled"}
    elif settings.format == THINKING_FORMAT_ENABLE_THINKING:
        body["enable_thinking"] = enabled
        if effort:
            body[effort_field] = effort
    elif settings.format == THINKING_FORMAT_CHAT_TEMPLATE_KWARGS:
        body["chat_template_kwargs"] = {"enable_thinking": enabled}
        if effort:
            body[effort_field] = effort
    elif settings.format == THINKING_FORMAT_OPENROUTER:
        if enabled:
            body["reasoning"] = {"effort": effort} if effort else {"enabled": True}
        else:
            body["reasoning"] = {"enabled": False}
