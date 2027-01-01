"""Anthropic Messages request mapping ported from WeKnora's Go adapter.

This module owns Anthropic wire conversion, response decoding, and SSE assembly.
The HTTP request lifecycle stays in a focused client adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
import binascii
import json
from io import BytesIO
from typing import Any, BinaryIO, Callable, Iterator, Mapping
from urllib.parse import urlparse

from rag_agentic.models.api import (
    API,
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    Options,
    StorageImageReader,
    TokenUsage,
    ThinkingLevelMap,
    cache_control_for,
    merge_extra_body,
    neutralize_message_special_tokens,
    resolve_cache_retention,
    resolve_image_url_for_llm,
    reasoning_effort_graded,
    signature_for,
    tag_signature,
)
from rag_agentic.models.sse import SSEReader
from rag_agentic.models.stream import (
    Delta,
    FinishReasonIncomplete,
    ResponseType,
    StreamAssembler,
    StreamResponse,
    ToolCallDelta,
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


def output_limit(
    options: Options | None, settings: AnthropicMessagesSettings | None = None
) -> int:
    """Return the max_tokens value sent, including thinking budget overhead."""
    settings = settings or AnthropicMessagesSettings()
    max_tokens = options.completion_budget() if options is not None else 0
    if max_tokens <= 0:
        max_tokens = settings.default_max_tokens if settings.default_max_tokens > 0 else 4096
    plan = _thinking_plan(options, settings)
    if plan.budget > 0 and max_tokens <= plan.budget:
        max_tokens = plan.budget + max(max_tokens, 1024)
    return max_tokens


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
    max_tokens = output_limit(options, settings)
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
        except (ValueError, binascii.Error):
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


def _usage_from(raw: Any, settings: AnthropicMessagesSettings) -> TokenUsage:
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("usage must be an object")
    read = _nonnegative_int(raw.get("cache_read_input_tokens"))
    written = _nonnegative_int(raw.get("cache_creation_input_tokens"))
    input_tokens = _nonnegative_int(raw.get("input_tokens", 0))
    output_tokens = _nonnegative_int(raw.get("output_tokens", 0))
    prompt = input_tokens + read + written
    usage = TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=output_tokens,
        total_tokens=prompt + output_tokens,
    )
    reported = (
        raw.get("cache_read_input_tokens") is not None
        or raw.get("cache_creation_input_tokens") is not None
    )
    if not reported and not settings.prompt_cache_accounting:
        usage.mark_prompt_cache_unsupported()
    else:
        usage.set_prompt_cache_usage(read, written, max(0, prompt - read), reported)
    return usage


def _nonnegative_int(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("usage token counts must be integers")
    if not -(1 << 63) <= value < (1 << 63):
        raise ValueError("usage token counts must fit in Go's 64-bit integer range")
    return max(0, value)


def parse_response(
    raw: bytes | bytearray | str | Mapping[str, Any],
    *,
    settings: AnthropicMessagesSettings | None = None,
) -> ChatResponse:
    """Decode a non-stream Messages API response into neutral chat data."""
    settings = settings or AnthropicMessagesSettings()
    try:
        response = raw if isinstance(raw, Mapping) else _parse_json(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"decode response: {exc}") from exc
    if not isinstance(response, Mapping):
        raise ValueError("decode response: expected an object")
    error = response.get("error")
    if error is not None:
        if not isinstance(error, Mapping):
            raise ValueError("decode response: error must be an object")
        if error.get("message"):
            raise ValueError(f"API error: {error['message']}")

    try:
        usage = _usage_from(response.get("usage", {}), settings)
    except ValueError as exc:
        raise ValueError(f"decode response: {exc}") from exc
    result = ChatResponse(usage=usage)
    texts: list[str] = []
    thoughts: list[str] = []
    thinking_blocks: list[dict[str, str]] = []
    content = response.get("content", [])
    if content is None:
        content = []
    if not isinstance(content, list):
        raise ValueError("decode response: content must be an array")
    for block in content:
        if not isinstance(block, Mapping):
            raise ValueError("decode response: content block must be an object")
        kind = block.get("type", "")
        if kind == "text":
            text = block.get("text", "")
            if not isinstance(text, str):
                raise ValueError("decode response: text block text must be a string")
            if text:
                texts.append(text)
        elif kind == "thinking":
            thinking = block.get("thinking", "")
            signature = block.get("signature", "")
            if not isinstance(thinking, str) or not isinstance(signature, str):
                raise ValueError("decode response: thinking fields must be strings")
            thoughts.append(thinking)
            stored_block = {"type": "thinking"}
            if thinking:
                stored_block["thinking"] = thinking
            if signature:
                stored_block["signature"] = signature
            thinking_blocks.append(stored_block)
            if signature:
                result.reasoning_signature = tag_signature(
                    API.ANTHROPIC_MESSAGES, signature
                )
        elif kind == "redacted_thinking":
            data = block.get("data", "")
            if not isinstance(data, str):
                raise ValueError(
                    "decode response: redacted thinking data must be a string"
                )
            stored_block = {"type": "redacted_thinking"}
            if data:
                stored_block["data"] = data
            thinking_blocks.append(stored_block)
        elif kind == "tool_use":
            if "input" not in block:
                arguments_json = "{}"
            else:
                arguments = block["input"]
                arguments_json = json.dumps(
                    arguments, ensure_ascii=False, separators=(",", ":")
                )
            result.tool_calls.append(
                LLMToolCall(
                    id=_string_field(block, "id"),
                    type="function",
                    function=FunctionCall(
                        name=_string_field(block, "name"), arguments=arguments_json
                    ),
                )
            )
    result.content = "".join(texts)
    result.reasoning_content = "".join(thoughts)
    if thinking_blocks:
        result.reasoning_metadata = {METADATA_THINKING_BLOCKS: thinking_blocks}
    result.finish_reason = map_stop_reason(
        _string_field(response, "stop_reason"), len(result.tool_calls), incomplete=False
    )
    return result


def _string_field(data: Mapping[str, Any], name: str) -> str:
    value = data.get(name, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"decode response: {name} must be a string")
    return value


def map_stop_reason(reason: str, tool_count: int, incomplete: bool) -> str:
    if incomplete or not reason:
        return FinishReasonIncomplete
    if reason in ("max_tokens", "model_context_window_exceeded"):
        return "length"
    if reason == "tool_use" or (tool_count > 0 and reason == "end_turn"):
        return "tool_calls"
    if reason == "refusal":
        return "content_filter"
    return reason


@dataclass
class _StreamTool:
    call: LLMToolCall
    initial: str = "{}"
    partial_json: list[str] = field(default_factory=list)
    closed: bool = False


@dataclass
class _AnthropicStreamState:
    tools: dict[int, _StreamTool] = field(default_factory=dict)
    tool_order: list[int] = field(default_factory=list)
    thinking: dict[int, dict[str, str]] = field(default_factory=dict)
    thinking_order: list[int] = field(default_factory=list)
    signature: str = ""
    stop: str = ""
    usage: TokenUsage | None = None

    def tool_index(self, content_index: int) -> int:
        if content_index not in self.tool_order:
            self.tool_order.append(content_index)
        return self.tool_order.index(content_index)

    def thinking_block(
        self, content_index: int, kind: str = "thinking"
    ) -> dict[str, str]:
        if content_index not in self.thinking:
            self.thinking[content_index] = {
                "type": kind,
                "thinking": "",
                "signature": "",
                "data": "",
            }
            self.thinking_order.append(content_index)
        return self.thinking[content_index]

    def calls(self) -> list[LLMToolCall]:
        calls = []
        for content_index in sorted(self.tools):
            tool = self.tools[content_index]
            if not tool.closed:
                continue
            arguments = "".join(tool.partial_json) or tool.initial
            calls.append(
                LLMToolCall(
                    id=tool.call.id,
                    type=tool.call.type,
                    function=FunctionCall(
                        name=tool.call.function.name, arguments=arguments
                    ),
                    provider_metadata=tool.call.provider_metadata,
                )
            )
        return calls

    def incomplete(self) -> bool:
        return any(not tool.closed for tool in self.tools.values())

    def thinking_metadata(self) -> list[dict[str, str]]:
        blocks = []
        for content_index in self.thinking_order:
            block = self.thinking[content_index]
            if block["type"] == "thinking":
                stored_block = {"type": "thinking"}
                stored_block.update(
                    {key: block[key] for key in ("thinking", "signature") if block[key]}
                )
                blocks.append(stored_block)
            elif block["type"] == "redacted_thinking":
                stored_block = {"type": "redacted_thinking"}
                if block["data"]:
                    stored_block["data"] = block["data"]
                blocks.append(stored_block)
        return blocks


def process_stream(
    body: BinaryIO | bytes | bytearray | str,
    *,
    model: str = "",
    settings: AnthropicMessagesSettings | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_packet: Callable[[bytes], None] | None = None,
    on_usage: Callable[[TokenUsage | None], None] | None = None,
) -> Iterator[StreamResponse]:
    """Consume Anthropic SSE events and yield neutral assembled responses."""
    settings = settings or AnthropicMessagesSettings()
    if isinstance(body, str):
        reader_body = BytesIO(body.encode("utf-8"))
    elif isinstance(body, (bytes, bytearray)):
        reader_body = BytesIO(bytes(body))
    else:
        reader_body = body
    assembler = StreamAssembler(model, is_cancelled=is_cancelled)
    reader = SSEReader(reader_body)
    state = _AnthropicStreamState()

    def finish() -> Iterator[StreamResponse]:
        calls = state.calls()
        assembler.replace_tool_calls(calls)
        assembler.reasoning_signature = tag_signature(
            API.ANTHROPIC_MESSAGES, state.signature
        )
        metadata = state.thinking_metadata()
        if metadata:
            assembler.reasoning_metadata = {METADATA_THINKING_BLOCKS: metadata}
        if state.usage is not None:
            assembler.set_usage(state.usage)
        reason = map_stop_reason(state.stop, len(calls), state.incomplete())
        yield from assembler.process(Delta(finish_reason=reason))
        if not assembler.aborted and on_usage is not None:
            on_usage(state.usage)
        yield from assembler.end()

    while not assembler.aborted:
        try:
            event = reader.read_event()
        except EOFError:
            yield from finish()
            return
        except Exception as exc:
            yield from assembler.fail(exc)
            return
        if event.done:
            yield from finish()
            return
        if not event.data:
            continue
        if on_packet is not None:
            on_packet(event.data)
        try:
            decoded = json.loads(event.data)
            if not isinstance(decoded, dict):
                raise ValueError("expected an object")
            _validate_stream_event(decoded)
            raw_error = decoded.get("error")
            if raw_error is not None:
                if raw_error.get("message"):
                    yield from assembler.fail(
                        ValueError(f"API stream error: {_string_field(raw_error, 'message')}")
                    )
                    return
            delta = _consume_stream_event(state, decoded, settings)
            if delta.content or delta.reasoning or delta.tool_calls:
                yield from assembler.process(delta)
            if decoded.get("type") == "message_stop":
                yield from finish()
                return
        except Exception as exc:
            message = str(exc)
            if not message.startswith("decode SSE response:"):
                message = f"decode SSE response: {message}"
            yield from assembler.fail(ValueError(message))
            return


def collect_stream(
    body: BinaryIO | bytes | bytearray | str,
    *,
    model: str = "",
    settings: AnthropicMessagesSettings | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> ChatResponse:
    """Fold a stream into one response when a proxy ignores stream=false."""
    result = ChatResponse()
    content: list[str] = []
    reasoning: list[str] = []
    for event in process_stream(
        body, model=model, settings=settings, is_cancelled=is_cancelled
    ):
        if event.response_type == ResponseType.ERROR:
            raise ValueError(event.content)
        if event.response_type == ResponseType.THINKING:
            reasoning.append(event.content)
        elif event.response_type == ResponseType.ANSWER:
            content.append(event.content)
            if event.tool_calls is not None:
                result.tool_calls = event.tool_calls
            if event.usage is not None:
                result.usage = event.usage
            if event.finish_reason:
                result.finish_reason = event.finish_reason
            if event.data:
                signature = event.data.get("reasoning_signature")
                metadata = event.data.get("reasoning_metadata")
                if isinstance(signature, str):
                    result.reasoning_signature = signature
                if isinstance(metadata, Mapping):
                    result.reasoning_metadata = metadata
    result.content = "".join(content)
    result.reasoning_content = "".join(reasoning)
    return result


def _consume_stream_event(
    state: _AnthropicStreamState,
    event: Mapping[str, Any],
    settings: AnthropicMessagesSettings,
) -> Delta:
    delta = Delta()
    event_type = _string_field(event, "type")
    index = event.get("index", 0)
    if index is None:
        index = 0
    if type(index) is not int:
        raise ValueError("event index must be an integer")

    if event_type == "message_start":
        message = event.get("message")
        if isinstance(message, dict):
            state.usage = _usage_from(message.get("usage", {}), settings)
    elif event_type == "content_block_start":
        block = event.get("content_block")
        if isinstance(block, dict):
            kind = block.get("type", "")
            if kind == "tool_use":
                initial_value = block.get("input")
                initial = (
                    "{}"
                    if initial_value is None
                    else json.dumps(
                        initial_value, ensure_ascii=False, separators=(",", ":")
                    )
                )
                state.tools[index] = _StreamTool(
                    call=LLMToolCall(
                        id=_string_field(block, "id"),
                        type="function",
                        function=FunctionCall(name=_string_field(block, "name")),
                    ),
                    initial=initial,
                )
                delta.tool_calls.append(
                    ToolCallDelta(
                        index=state.tool_index(index),
                        id=state.tools[index].call.id,
                        type="function",
                        name=state.tools[index].call.function.name,
                    )
                )
            elif kind == "redacted_thinking":
                state.thinking_block(index, kind)["data"] = _string_field(block, "data")
            elif kind == "thinking":
                thinking = _string_field(block, "thinking")
                if thinking:
                    state.thinking_block(index)["thinking"] += thinking
                    delta.reasoning = thinking
            elif kind == "text":
                delta.content = _string_field(block, "text")
    elif event_type == "content_block_delta":
        raw_delta = event.get("delta")
        if not isinstance(raw_delta, dict):
            return delta
        kind = raw_delta.get("type", "")
        if kind == "text_delta":
            delta.content = _string_field(raw_delta, "text")
        elif kind == "thinking_delta":
            delta.reasoning = _string_field(raw_delta, "thinking")
            state.thinking_block(index)["thinking"] += delta.reasoning
        elif kind == "signature_delta":
            block = state.thinking_block(index)
            block["signature"] += _string_field(raw_delta, "signature")
            state.signature = block["signature"]
        elif kind == "input_json_delta":
            tool = state.tools.get(index)
            if tool is not None:
                partial = _string_field(raw_delta, "partial_json")
                tool.partial_json.append(partial)
                delta.tool_calls.append(
                    ToolCallDelta(index=state.tool_index(index), arguments=partial)
                )
    elif event_type == "content_block_stop":
        tool = state.tools.get(index)
        if tool is not None:
            tool.closed = True
            if not any(tool.partial_json):
                delta.tool_calls.append(
                    ToolCallDelta(index=state.tool_index(index), arguments=tool.initial)
                )
    elif event_type == "message_delta":
        raw_delta = event.get("delta")
        if isinstance(raw_delta, dict) and raw_delta.get("stop_reason"):
            state.stop = _string_field(raw_delta, "stop_reason")
        if isinstance(event.get("usage"), dict):
            usage = _usage_from(event["usage"], settings)
            if state.usage is not None:
                usage.prompt_tokens = max(
                    usage.prompt_tokens, state.usage.prompt_tokens
                )
                usage.set_prompt_cache_usage(
                    max(usage.cache_read_tokens, state.usage.cache_read_tokens),
                    max(usage.cache_write_tokens, state.usage.cache_write_tokens),
                    max(
                        0,
                        usage.prompt_tokens
                        - max(usage.cache_read_tokens, state.usage.cache_read_tokens),
                    ),
                    usage.cache_reported or state.usage.cache_reported,
                )
                usage.total_tokens = usage.prompt_tokens + usage.completion_tokens
            state.usage = usage
    return delta


def _validate_stream_event(event: Mapping[str, Any]) -> None:
    """Validate typed fields as Go's ``json.Unmarshal(streamEvent)`` does.

    Unknown event types are ignored by both clients, but the Go decoder still
    validates fields declared on the event union before dispatching the type.
    Keeping that boundary strict prevents malformed chunks from becoming a
    seemingly clean EOF in Python.
    """
    _string_field(event, "type")
    index = event.get("index")
    if index is not None and type(index) is not int:
        raise ValueError("event index must be an integer")
    if index is not None and not -(1 << 63) <= index < (1 << 63):
        raise ValueError("event index must fit in Go's 64-bit integer range")

    content_block = event.get("content_block")
    if content_block is not None:
        if not isinstance(content_block, dict):
            raise ValueError("content_block must be an object or null")
        for name in ("type", "text", "id", "name", "thinking", "signature", "data"):
            _string_field(content_block, name)

    message = event.get("message")
    if message is not None:
        if not isinstance(message, dict):
            raise ValueError("message must be an object or null")
        usage = message.get("usage")
        if usage is not None:
            _validate_usage_block(usage, "message.usage")

    raw_delta = event.get("delta")
    if raw_delta is not None:
        if not isinstance(raw_delta, dict):
            raise ValueError("delta must be an object or null")
        for name in ("type", "text", "thinking", "signature", "stop_reason", "partial_json"):
            _string_field(raw_delta, name)

    usage = event.get("usage")
    if usage is not None:
        _validate_usage_block(usage, "usage")

    error = event.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise ValueError("error must be an object or null")
        _string_field(error, "type")
        _string_field(error, "message")


def _validate_usage_block(raw: Any, field_name: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError(f"{field_name} must be an object or null")
    for name in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        value = raw.get(name)
        if value is not None and type(value) is not int:
            raise ValueError(f"{field_name}.{name} must be an integer")
        if value is not None and not -(1 << 63) <= value < (1 << 63):
            raise ValueError(
                f"{field_name}.{name} must fit in Go's 64-bit integer range"
            )
