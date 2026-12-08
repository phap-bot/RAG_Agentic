"""OpenAI Chat Completions protocol behavior shared by compatible vendors.

Thinking request mapping is ported from Tencent/WeKnora's
``internal/models/api/openaicompletions/request.go`` and
``internal/models/api/compat_settings.go`` (see the repository LICENSE).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rag_agentic.models.api import (
    REASONING_OFF,
    Message,
    Options,
    StorageImageReader,
    ThinkingLevelMap,
    apply_cache_control_breakpoints,
    cache_control_for,
    clamp_prompt_cache_key,
    merge_extra_body,
    neutralize_message_special_tokens,
    resolve_image_url_for_llm,
    resolve_cache_retention,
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


@dataclass
class RequestSettings:
    """Resolved vendor capabilities used to assemble a request body."""

    max_tokens_field: str = "max_completion_tokens"
    supports_usage_in_streaming: bool = True
    supports_store: bool = False
    supports_temperature: bool = True
    fixed_temperature: float | None = None
    supports_seed: bool = True
    supports_parallel_tool_calls: bool = True
    tool_choice_modes: Sequence[str] = ("none", "auto", "required", "function")
    supports_response_format: bool = True
    prompt_cache_key: bool = False
    cache_control_format: str = ""
    extra_body: Mapping[str, Any] | None = None

    def allows_tool_choice(self, mode: str) -> bool:
        return mode in self.tool_choice_modes


def _format_json(format_value: Any) -> str:
    if isinstance(format_value, bytes):
        return format_value.decode("utf-8")
    if isinstance(format_value, str):
        return format_value
    return json.dumps(format_value, separators=(",", ":"), ensure_ascii=False)


def _has_format(format_value: Any) -> bool:
    return format_value is not None and format_value != "" and format_value != b""


def _apply_sampling(body: dict[str, Any], options: Options, settings: RequestSettings) -> None:
    if not settings.supports_temperature:
        return
    if options.isolated:
        body["temperature"] = 0.0
    elif settings.fixed_temperature is not None:
        body["temperature"] = settings.fixed_temperature
        return
    elif options.temperature > 0:
        body["temperature"] = options.temperature
    if options.top_p > 0:
        body["top_p"] = options.top_p
    if options.frequency_penalty > 0:
        body["frequency_penalty"] = options.frequency_penalty
    if options.presence_penalty > 0:
        body["presence_penalty"] = options.presence_penalty
    if options.seed > 0 and settings.supports_seed:
        body["seed"] = options.seed


def _apply_tools(body: dict[str, Any], options: Options, settings: RequestSettings) -> None:
    if not options.tools:
        return
    tools: list[dict[str, Any]] = []
    for tool in options.tools:
        function: dict[str, Any] = {
            "name": tool.function.name,
            "description": tool.function.description,
        }
        if tool.function.parameters is not None:
            # Go's json.RawMessage considers a non-nil `{}` present.
            function["parameters"] = tool.function.parameters
        tools.append({"type": tool.type or "function", "function": function})
    body["tools"] = tools
    if options.parallel_tool_calls is not None and settings.supports_parallel_tool_calls:
        body["parallel_tool_calls"] = options.parallel_tool_calls
    if options.tool_choice in ("none", "required", "auto"):
        if settings.allows_tool_choice(options.tool_choice):
            body["tool_choice"] = options.tool_choice
    elif options.tool_choice and settings.allows_tool_choice("function"):
        body["tool_choice"] = {"type": "function", "function": {"name": options.tool_choice}}


def build_request_body(
    messages: Sequence[Message],
    options: Options | None,
    *,
    model: str,
    settings: RequestSettings | None = None,
    stream: bool = False,
    message_settings: MessageSettings | None = None,
    thinking_settings: ThinkingSettings | None = None,
    thinking_levels: ThinkingLevelMap | None = None,
    reasoning: bool = False,
    image_resolver: StorageImageReader | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    """Assemble the Chat Completions JSON body without performing HTTP I/O."""
    settings = settings or RequestSettings()
    message_settings = message_settings or MessageSettings()
    thinking_settings = thinking_settings or ThinkingSettings()
    thinking_levels = thinking_levels or ThinkingLevelMap()

    wire_messages = convert_messages(
        messages,
        message_settings,
        reasoning=reasoning,
        image_resolver=image_resolver,
    )
    if options is not None and options.runtime_notice:
        wire_messages.extend(
            convert_messages(
                [Message(role="system", content=options.runtime_notice)],
                message_settings,
                reasoning=reasoning,
                image_resolver=image_resolver,
            )
        )
    body: dict[str, Any] = {"model": model, "messages": wire_messages}
    if stream:
        body["stream"] = True
        if settings.supports_usage_in_streaming:
            body["stream_options"] = {"include_usage": True}
    if settings.supports_store:
        body["store"] = False

    if options is not None:
        _apply_sampling(body, options, settings)
        budget = options.completion_budget()
        if budget > 0:
            body[settings.max_tokens_field or "max_completion_tokens"] = budget
        _apply_tools(body, options, settings)
        if _has_format(options.format) and settings.supports_response_format:
            body["response_format"] = {"type": "json_object"}
            if wire_messages and isinstance(wire_messages[-1].get("content"), str):
                wire_messages[-1]["content"] += f"\nUse this JSON schema: {_format_json(options.format)}"
        retention = resolve_cache_retention(options)
        if settings.prompt_cache_key and retention != "none":
            key = clamp_prompt_cache_key(options.prompt_cache_key or session_id)
            if key:
                body["prompt_cache_key"] = key
                if retention == "long":
                    body["prompt_cache_retention"] = "24h"

    apply_thinking(body, options, thinking_settings, thinking_levels, stream)
    merge_extra_body(body, settings.extra_body or {}, options is not None and options.isolated)
    if "max_tokens" in body and "max_completion_tokens" in body:
        if settings.max_tokens_field == "max_tokens":
            del body["max_completion_tokens"]
        else:
            del body["max_tokens"]

    if settings.cache_control_format == "anthropic":
        marker = cache_control_for(resolve_cache_retention(options), "1h")
        apply_cache_control_breakpoints(body, marker)
    return body


def decode_message_content(raw: str | bytes | bytearray) -> tuple[str, str]:
    """Decode a Chat Completions content value into (text, thinking).

    OpenAI usually returns a JSON string, while some compatible endpoints
    return typed content parts. Null and empty values produce empty strings;
    malformed JSON or incompatible top-level/part fields raise ValueError so
    callers cannot silently persist a truncated answer.
    """
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError(f"decode message content: {exc}") from exc
    if value is None:
        return "", ""
    if isinstance(value, str):
        return value, ""
    if not isinstance(value, list):
        raise ValueError("decode message content: expected a string, array, or null")

    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for index, raw_part in enumerate(value):
        if raw_part is None:
            part: dict[str, Any] = {}
        elif isinstance(raw_part, dict):
            part = raw_part
        else:
            raise ValueError(f"decode message content: part {index} must be an object or null")
        part_type = part.get("type", "")
        part_text = part.get("text", "")
        if part_type is None:
            part_type = ""
        if part_text is None:
            part_text = ""
        if not isinstance(part_type, str) or not isinstance(part_text, str):
            raise ValueError(f"decode message content: invalid string field in part {index}")
        if part_type == "text":
            text_parts.append(part_text)
        elif part_type == "thinking":
            thinking_parts.append(_parts_text(part.get("thinking")))
    return "".join(text_parts), "".join(thinking_parts)


def _parts_text(value: Any) -> str:
    """Read text from Mistral's nested thinking value; invalid shapes are empty."""
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    fragments: list[str] = []
    for part in value:
        if part is None:
            continue
        if not isinstance(part, dict):
            return ""
        text = part.get("text", "")
        if text is None:
            text = ""
        if not isinstance(text, str):
            return ""
        fragments.append(text)
    return "".join(fragments)


def split_think_tags(content: str) -> tuple[str, str]:
    """Split a leading inline ``<think>...</think>`` block into answer/reasoning."""
    start, end = "<think>", "</think>"
    trimmed = content.strip()
    if not trimmed.startswith(start):
        return content, ""
    end_index = trimmed.rfind(end)
    if end_index < 0:
        return "", trimmed[len(start) :].strip()
    return trimmed[end_index + len(end) :].strip(), trimmed[len(start) : end_index].strip()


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
