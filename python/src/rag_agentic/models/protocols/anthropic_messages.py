"""Anthropic Messages request mapping ported from WeKnora's Go adapter.

This module owns only provider wire conversion. HTTP lifecycle and response
decoding are migrated separately so the request contract can be parity tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import json
from typing import Any, Mapping
from urllib.parse import urlparse

from rag_agentic.models.api import (
    API,
    Message,
    Options,
    StorageImageReader,
    ThinkingLevelMap,
    cache_control_for,
    merge_extra_body,
    neutralize_message_special_tokens,
    resolve_cache_retention,
    resolve_image_url_for_llm,
    reasoning_effort_graded,
    signature_for,
)


METADATA_REDACTED_THINKING = "anthropic_redacted_thinking"
METADATA_THINKING_BLOCKS = "anthropic_thinking_blocks"


@dataclass
class AnthropicMessagesSettings:
    thinking_mode: str = "budget"
    thinking_off_type: str = ""
    supports_effort: bool = False
    thinking_budgets: Mapping[str, int] = field(
        default_factory=lambda: {
            "minimal": 1024,
            "low": 2048,
            "medium": 8192,
            "high": 16384,
            "xhigh": 32768,
            "max": 63999,
        }
    )
    thinking_levels: ThinkingLevelMap = field(default_factory=ThinkingLevelMap)
    default_max_tokens: int = 4096
    supports_temperature: bool = True
    temperature_with_thinking: bool = False
    supports_top_p: bool = True
    supports_cache_control: bool = True
    supports_cache_control_on_tool: bool = True
    long_cache_ttl: str = "1h"
    version: str = "2023-06-01"
    beta_headers: tuple[str, ...] = ()
    interleaved_thinking_beta: str = "interleaved-thinking-2025-05-14"
    prompt_cache_accounting: bool = True
    extra_body: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class _ThinkingPlan:
    enabled: bool = False
    body: dict[str, Any] | None = None
    effort: str = ""
    budget: int = 0


def _thinking_plan(
    options: Options | None, settings: AnthropicMessagesSettings
) -> _ThinkingPlan:
    level, requested = options.reasoning() if options is not None else ("", False)
    if not requested:
        return _ThinkingPlan()
    levels = settings.thinking_levels
    if reasoning_effort_graded(level):
        level = levels.clamp(level)
    enabled = level != "off"
    if not enabled:
        if levels.supports("off") and settings.thinking_mode == "adaptive":
            return _ThinkingPlan(
                body={"type": settings.thinking_off_type or "disabled"}
            )
        return _ThinkingPlan()

    plan = _ThinkingPlan(enabled=True)
    if settings.thinking_mode == "adaptive":
        plan.body = {"type": "adaptive", "display": "summarized"}
        if reasoning_effort_graded(level) and settings.supports_effort:
            plan.effort = levels.value(level)
        return plan

    budget = options.thinking_budget_tokens if options is not None else 0
    if budget <= 0:
        budget_level = level if reasoning_effort_graded(level) else "medium"
        budget = settings.thinking_budgets.get(budget_level, 0)
    plan.budget = max(1024, budget)
    plan.body = {"type": "enabled", "budget_tokens": plan.budget}
    return plan


def build_request_body(
    messages: list[Message],
    options: Options | None,
    *,
    model: str,
    stream: bool = False,
    settings: AnthropicMessagesSettings | None = None,
    storage_reader: StorageImageReader | None = None,
) -> dict[str, Any]:
    """Convert neutral chat inputs into a Messages API request object."""
    settings = settings or AnthropicMessagesSettings()
    body: dict[str, Any] = {"model": model}
    if stream:
        body["stream"] = True

    plan = _thinking_plan(options, settings)
    max_tokens = options.completion_budget() if options is not None else 0
    if max_tokens <= 0:
        max_tokens = (
            settings.default_max_tokens if settings.default_max_tokens > 0 else 4096
        )
    if plan.budget > 0 and max_tokens <= plan.budget:
        max_tokens = plan.budget + max(max_tokens, 1024)
    body["max_tokens"] = max_tokens

    if options is not None:
        accepts_temperature = settings.supports_temperature and (
            not plan.enabled or settings.temperature_with_thinking
        )
        if options.isolated and accepts_temperature:
            body["temperature"] = 0.0
        elif accepts_temperature and options.temperature > 0:
            body["temperature"] = options.temperature
        elif settings.supports_top_p and options.top_p > 0 and not plan.enabled:
            body["top_p"] = options.top_p

    marker = None
    if settings.supports_cache_control:
        marker = cache_control_for(
            resolve_cache_retention(options), settings.long_cache_ttl
        )

    if options is not None and options.tools:
        tools = []
        for item in options.tools:
            schema = item.function.parameters
            if schema is None or schema == "" or schema == b"":
                schema = {"type": "object", "properties": {}}
            elif isinstance(schema, (bytes, bytearray, str)):
                try:
                    schema = _parse_json(schema)
                except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
                    raise ValueError(
                        f"marshal tool schema for {item.function.name}: {exc}"
                    ) from exc
            tools.append(
                {
                    "name": item.function.name,
                    "description": item.function.description,
                    "input_schema": schema,
                }
            )
        if marker is not None and settings.supports_cache_control_on_tool:
            tools[-1]["cache_control"] = dict(marker)
        body["tools"] = tools

        choice: dict[str, Any] = {"type": "auto"}
        if options.tool_choice == "required":
            choice["type"] = "any"
        elif options.tool_choice == "none":
            choice["type"] = "none"
        elif options.tool_choice not in ("", "auto"):
            choice.update(type="tool", name=options.tool_choice)
        if options.parallel_tool_calls is not None and choice["type"] != "none":
            choice["disable_parallel_tool_use"] = not options.parallel_tool_calls
        body["tool_choice"] = choice

    system, converted = _convert_messages(messages, storage_reader)
    system_text = "\n\n".join(system)
    if marker is None:
        if system_text:
            body["system"] = system_text
    else:
        if system_text:
            body["system"] = [
                {"type": "text", "text": system_text, "cache_control": dict(marker)}
            ]
        if converted:
            last_content = converted[-1]["content"]
            if isinstance(last_content, str):
                if last_content:
                    converted[-1]["content"] = [
                        {
                            "type": "text",
                            "text": last_content,
                            "cache_control": dict(marker),
                        }
                    ]
            elif last_content:
                last_content[-1]["cache_control"] = dict(marker)
    body["messages"] = converted
    if options is not None and options.runtime_notice:
        body["messages"].append({"role": "user", "content": options.runtime_notice})

    if plan.body is not None:
        body["thinking"] = plan.body
    if plan.effort:
        body["output_config"] = {"effort": plan.effort}
    merge_extra_body(
        body, settings.extra_body, options.isolated if options is not None else False
    )
    return body


def beta_header(
    settings: AnthropicMessagesSettings,
    plan: _ThinkingPlan | Mapping[str, Any] | None,
    options: Options | None,
    user_value: str = "",
) -> str:
    """Compose catalog, feature, and user beta values in stable unique order."""
    seen: set[str] = set()
    result: list[str] = []

    def add(value: str) -> None:
        for item in value.split(","):
            item = item.strip()
            if item and item not in seen:
                seen.add(item)
                result.append(item)

    for value in settings.beta_headers:
        add(value)
    is_thinking_enabled = (
        plan.enabled
        if isinstance(plan, _ThinkingPlan)
        else bool(plan and plan.get("type") in ("enabled", "adaptive"))
    )
    if (
        is_thinking_enabled
        and settings.thinking_mode != "adaptive"
        and settings.interleaved_thinking_beta
        and options is not None
        and options.tools
    ):
        add(settings.interleaved_thinking_beta)
    add(user_value)
    return ",".join(result)


def _convert_messages(
    messages: list[Message],
    storage_reader: StorageImageReader | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    system: list[str] = []
    result: list[dict[str, Any]] = []
    for original in messages:
        message = neutralize_message_special_tokens(original)
        content = message.content.strip()
        if message.role == "system":
            if not content:
                content = _text_from_multi(message.multi_content)
            if content:
                system.append(content)
        elif message.role == "assistant":
            blocks = _assistant_blocks(message, content)
            if not blocks:
                continue
            if (
                len(blocks) == 1
                and blocks[0]["type"] == "text"
                and not message.tool_calls
            ):
                result.append({"role": "assistant", "content": blocks[0]["text"]})
            else:
                result.append({"role": "assistant", "content": blocks})
        elif message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            if result and result[-1]["role"] == "user":
                existing = result[-1]["content"]
                if (
                    isinstance(existing, list)
                    and existing
                    and existing[0].get("type") == "tool_result"
                ):
                    existing.append(block)
                    continue
            result.append({"role": "user", "content": [block]})
        else:
            blocks = _user_blocks(message, content, storage_reader)
            if not blocks:
                continue
            if len(blocks) == 1 and blocks[0]["type"] == "text":
                result.append({"role": "user", "content": blocks[0]["text"]})
            else:
                result.append({"role": "user", "content": blocks})
    return system, result


def _assistant_blocks(message: Message, content: str) -> list[dict[str, Any]]:
    blocks = _replay_thinking_blocks(message)
    if not content:
        content = _text_from_multi(message.multi_content)
    if content:
        blocks.append({"type": "text", "text": content})
    for call in message.tool_calls:
        try:
            arguments = (
                _parse_json(call.function.arguments) if call.function.arguments else {}
            )
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
            arguments = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": call.id,
                "name": call.function.name,
                "input": arguments,
            }
        )
    return blocks


def _replay_thinking_blocks(message: Message) -> list[dict[str, Any]]:
    metadata = message.reasoning_metadata
    raw = metadata.get(METADATA_THINKING_BLOCKS)
    if raw:
        try:
            stored = (
                json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
            )
            if isinstance(stored, list):
                blocks = []
                for item in stored:
                    if not isinstance(item, dict):
                        continue
                    if item.get("type") == "thinking" and item.get("signature"):
                        blocks.append(
                            {
                                "type": "thinking",
                                "thinking": item.get("thinking", ""),
                                "signature": item["signature"],
                            }
                        )
                    elif item.get("type") == "redacted_thinking":
                        blocks.append(
                            {"type": "redacted_thinking", "data": item.get("data", "")}
                        )
                return blocks
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            pass

    blocks = []
    raw_redacted = metadata.get(METADATA_REDACTED_THINKING)
    if raw_redacted:
        try:
            redacted = (
                json.loads(raw_redacted)
                if isinstance(raw_redacted, (str, bytes, bytearray))
                else raw_redacted
            )
            if isinstance(redacted, list):
                blocks.extend(
                    {"type": "redacted_thinking", "data": data}
                    for data in redacted
                    if isinstance(data, str)
                )
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
            pass
    signature = signature_for(API.ANTHROPIC_MESSAGES, message.reasoning_signature)
    if message.reasoning_content and signature:
        blocks.append(
            {
                "type": "thinking",
                "thinking": message.reasoning_content,
                "signature": signature,
            }
        )
    return blocks


def _user_blocks(
    message: Message, content: str, storage_reader: StorageImageReader | None
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []

    def add_image(reference: str) -> None:
        source = _image_source(reference, storage_reader)
        if source is not None:
            blocks.append({"type": "image", "source": source})

    if message.multi_content:
        for part in message.multi_content:
            if part.type == "text" and part.text.strip():
                blocks.append({"type": "text", "text": part.text.strip()})
            elif part.type == "image_url" and part.image_url is not None:
                add_image(part.image_url.url)
        if content:
            blocks.append({"type": "text", "text": content})
        return blocks
    for image in message.images:
        add_image(image)
    if content:
        blocks.append({"type": "text", "text": content})
    return blocks


def _image_source(
    reference: str, storage_reader: StorageImageReader | None
) -> dict[str, str] | None:
    reference = resolve_image_url_for_llm(reference, storage_reader)
    if reference.startswith("data:"):
        separator = reference.find(";base64,")
        if separator < 0:
            return None
        media_type = reference[len("data:") : separator]
        data = reference[separator + len(";base64,") :]
        try:
            base64.b64decode(data, validate=True)
        except (ValueError, base64.binascii.Error):
            return None
        return {"type": "base64", "media_type": media_type, "data": data}
    parsed = urlparse(reference)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return {"type": "url", "url": reference}
    return None


def _text_from_multi(parts: list[Any]) -> str:
    return "\n".join(
        part.text.strip() for part in parts if part.type == "text" and part.text.strip()
    )


def _parse_json(value: str | bytes | bytearray) -> Any:
    def reject_constant(constant: str) -> None:
        raise ValueError(f"invalid JSON constant: {constant}")

    return json.loads(value, parse_constant=reject_constant)
