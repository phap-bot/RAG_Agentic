"""OpenAI Chat Completions protocol behavior shared by compatible vendors.

Request, response, and DSML recovery behavior is ported from Tencent/WeKnora's
``internal/models/api/openaicompletions/{request.go,client.go,dsml.go}`` and
``internal/models/api/compat_settings.go`` (see the repository LICENSE).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from io import BytesIO
from typing import Any, BinaryIO, Callable, Iterator, Mapping, Sequence

from rag_agentic.models.api import (
    REASONING_OFF,
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    Options,
    StorageImageReader,
    TokenUsage,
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
from rag_agentic.models.protocols.openai_completions_dsml import DSMLFilter, extract_dsml_tool_calls
from rag_agentic.models.sse import SSEReader
from rag_agentic.models.stream import (
    Delta,
    StreamAssembler,
    StreamResponse,
    ToolCallDelta,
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
    if (
        options is not None
        and options.require_image_input
        and not message_settings.supports_multi_content
    ):
        raise ValueError(
            f'model "{model}" cannot receive required images with '
            "supports_multi_content=false"
        )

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


@dataclass
class ResponseSettings:
    """Resolved settings that affect OpenAI-compatible response decoding."""

    reasoning_fields: Sequence[str] = ("reasoning_content", "reasoning", "reasoning_text")
    tool_call_extra_fields: Sequence[str] = ()
    prompt_cache_accounting: bool = False


def _wire_string(value: Any, field: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    raise ValueError(f"decode response: {field} must be a string")


def _wire_int(value: Any, field: str) -> int:
    if value is None:
        return 0
    if type(value) is int and -(1 << 63) <= value < (1 << 63):
        return value
    raise ValueError(f"decode response: {field} must be an integer in Go's 64-bit range")


def _optional_int(obj: Mapping[str, Any], key: str, field: str) -> int | None:
    if key not in obj or obj[key] is None:
        return None
    return _wire_int(obj[key], field)


def _normalize_openai_usage(raw_usage: Any, cache_accounting: bool) -> TokenUsage:
    usage_raw = {} if raw_usage is None else raw_usage
    if not isinstance(usage_raw, dict):
        raise ValueError("decode response: usage must be an object or null")
    prompt = _wire_int(usage_raw.get("prompt_tokens"), "usage.prompt_tokens")
    completion = _wire_int(usage_raw.get("completion_tokens"), "usage.completion_tokens")
    total = _wire_int(usage_raw.get("total_tokens"), "usage.total_tokens")
    if total == 0:
        total = prompt + completion
    result = TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)

    hit = _optional_int(usage_raw, "prompt_cache_hit_tokens", "usage.prompt_cache_hit_tokens")
    miss = _optional_int(usage_raw, "prompt_cache_miss_tokens", "usage.prompt_cache_miss_tokens")
    cached = _optional_int(usage_raw, "cached_tokens", "usage.cached_tokens")
    cache_read = _optional_int(usage_raw, "cache_read_input_tokens", "usage.cache_read_input_tokens")
    cache_write = _optional_int(usage_raw, "cache_creation_input_tokens", "usage.cache_creation_input_tokens")
    prompt_details = usage_raw.get("prompt_tokens_details")
    if prompt_details is not None and not isinstance(prompt_details, dict):
        raise ValueError("decode response: usage.prompt_tokens_details must be an object or null")
    prompt_details = prompt_details or {}
    detail_read = _optional_int(prompt_details, "cached_tokens", "usage.prompt_tokens_details.cached_tokens")
    detail_write = _optional_int(prompt_details, "cache_write_tokens", "usage.prompt_tokens_details.cache_write_tokens")
    completion_details = usage_raw.get("completion_tokens_details")
    if completion_details is not None and not isinstance(completion_details, dict):
        raise ValueError("decode response: usage.completion_tokens_details must be an object or null")
    if completion_details is not None:
        _wire_int(completion_details.get("reasoning_tokens"), "usage.completion_tokens_details.reasoning_tokens")

    if hit is not None or miss is not None:
        result.set_prompt_cache_usage(hit or 0, 0, miss or 0, True)
    elif cache_read is not None or cache_write is not None:
        result.set_prompt_cache_usage(cache_read or 0, cache_write or 0, max(0, prompt - (cache_read or 0)), True)
    else:
        if detail_read is not None or detail_write is not None:
            result.set_prompt_cache_usage(detail_read or 0, detail_write or 0, max(0, prompt - (detail_read or 0)), True)
        elif cached is not None:
            result.set_prompt_cache_usage(cached, 0, max(0, prompt - cached), True)
        elif cache_accounting:
            result.set_prompt_cache_usage(0, 0, 0, False)
        else:
            result.mark_prompt_cache_unsupported()
    return result


def _decode_response_tool_call(raw: Any, index: int, extra_fields: Sequence[str]) -> LLMToolCall:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"decode tool call {index}: expected an object")
    call_id = _wire_string(raw.get("id"), f"tool_calls[{index}].id")
    call_type = _wire_string(raw.get("type"), f"tool_calls[{index}].type")
    function_raw = raw.get("function")
    if function_raw is None:
        function_raw = {}
    if not isinstance(function_raw, dict):
        raise ValueError(f"decode tool call {index}: function must be an object")
    name = _wire_string(function_raw.get("name"), f"tool_calls[{index}].function.name")
    arguments = _wire_string(function_raw.get("arguments"), f"tool_calls[{index}].function.arguments")
    metadata = {
        key: raw[key]
        for key in extra_fields
        if key in raw and raw[key] is not None
    }
    return LLMToolCall(
        id=call_id,
        type=call_type or "function",
        function=FunctionCall(name=name, arguments=arguments),
        provider_metadata=metadata,
    )


def _reasoning_text(message: Mapping[str, Any], fields: Sequence[str], fallback: str) -> str:
    decoded = {
        field: _wire_string(message.get(field), f"message.{field}")
        for field in ("reasoning_content", "reasoning", "reasoning_text")
    }
    for field in fields:
        if field in ("reasoning_content", "reasoning", "reasoning_text"):
            value = decoded[field]
            if value:
                return value
    return fallback


def parse_response(
    raw: str | bytes | bytearray,
    *,
    settings: ResponseSettings | None = None,
    options: Options | None = None,
) -> ChatResponse:
    """Decode a non-streaming Chat Completions envelope into neutral models."""
    settings = settings or ResponseSettings()
    try:
        envelope = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError(f"decode response: {exc}") from exc
    if envelope is None:
        envelope = {}
    if not isinstance(envelope, dict):
        raise ValueError("decode response: expected an object")
    api_error = envelope.get("error")
    if api_error is not None:
        if not isinstance(api_error, dict):
            raise ValueError("decode response: error must be an object or null")
        error_message = _wire_string(api_error.get("message"), "error.message")
        _wire_string(api_error.get("type"), "error.type")
        if error_message:
            raise ValueError(f"API error: {error_message}")
    choices = envelope.get("choices")
    if choices is None:
        choices = []
    if not isinstance(choices, list):
        raise ValueError("decode response: choices must be an array")
    if not choices:
        raise ValueError("no response from API")
    choice = choices[0]
    if choice is None:
        choice = {}
    if not isinstance(choice, dict):
        raise ValueError("decode response: choice must be an object")
    _wire_int(choice.get("index"), "choice.index")
    message = choice.get("message")
    if message is None:
        message = {}
    if not isinstance(message, dict):
        raise ValueError("decode response: message must be an object")
    _wire_string(message.get("role"), "message.role")

    content_raw = json.dumps(message.get("content"), separators=(",", ":"), ensure_ascii=False)
    content_text, content_thinking = decode_message_content(content_raw)
    content, inline_reasoning = split_think_tags(content_text)
    content += _wire_string(message.get("refusal"), "message.refusal")
    reasoning_content = _reasoning_text(message, settings.reasoning_fields, content_thinking)
    if reasoning_content == "":
        reasoning_content = inline_reasoning
    result = ChatResponse(
        content=content,
        reasoning_content=reasoning_content,
        finish_reason=_wire_string(choice.get("finish_reason"), "choice.finish_reason"),
    )
    if "reasoning_details" in message:
        result.reasoning_metadata = {"reasoning_details": message["reasoning_details"]}

    raw_calls = message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ValueError("decode response: message.tool_calls must be an array")
    for index, call in enumerate(raw_calls):
        if isinstance(call, dict) and "index" in call:
            _wire_int(call.get("index"), f"tool_calls[{index}].index")
    result.tool_calls = [
        _decode_response_tool_call(call, index, settings.tool_call_extra_fields)
        for index, call in enumerate(raw_calls)
    ]
    if result.finish_reason in ("stop", "tool_calls"):
        remaining_content, recovered_calls = extract_dsml_tool_calls(result.content, options)
        if recovered_calls:
            result.content = remaining_content
            if not result.tool_calls:
                result.tool_calls = recovered_calls
                result.finish_reason = "tool_calls"
    result.usage = _normalize_openai_usage(envelope.get("usage"), settings.prompt_cache_accounting)
    return result


class _StreamToolIndex:
    """Assign stable indices when a compatible endpoint omits tool indices."""

    def __init__(self) -> None:
        self.started = False
        self.last_id = ""
        self.last = 0
        self.next = 0

    def resolve(self, explicit: int | None, call_id: str) -> int:
        if explicit is not None:
            self.started = True
            self.last = explicit
            if call_id:
                self.last_id = call_id
            self.next = max(self.next, explicit + 1)
            return explicit
        if not self.started or (call_id and call_id != self.last_id):
            self.started = True
            self.last = self.next
            self.next += 1
        if call_id:
            self.last_id = call_id
        return self.last


def _decode_stream_tool_calls(
    raw_calls: Any,
    indexes: _StreamToolIndex,
    extra_fields: Sequence[str],
) -> tuple[list[ToolCallDelta], list[tuple[int, dict[str, Any]]]]:
    if raw_calls is None:
        return [], []
    if not isinstance(raw_calls, list):
        raise ValueError("decode stream chunk: delta.tool_calls must be an array")
    deltas: list[ToolCallDelta] = []
    metadata: list[tuple[int, dict[str, Any]]] = []
    for position, raw in enumerate(raw_calls):
        try:
            call = _decode_response_tool_call(raw, position, extra_fields)
            wire_call = raw if isinstance(raw, dict) else {}
            explicit = None
            if "index" in wire_call:
                explicit = _optional_int(wire_call, "index", f"tool_calls[{position}].index")
        except Exception as exc:
            raise ValueError(f"decode tool call {position}: {exc}") from exc
        index = indexes.resolve(explicit, call.id)
        deltas.append(
            ToolCallDelta(
                index=index,
                id=call.id,
                type=_wire_string(wire_call.get("type"), f"tool_calls[{position}].type"),
                name=call.function.name,
                arguments=call.function.arguments,
            )
        )
        if call.provider_metadata:
            metadata.append((index, call.provider_metadata))
    return deltas, metadata


def process_stream(
    body: BinaryIO | bytes | bytearray | str,
    *,
    model: str = "",
    options: Options | None = None,
    settings: ResponseSettings | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_packet: Callable[[bytes], None] | None = None,
    on_usage: Callable[[TokenUsage | None], None] | None = None,
) -> Iterator[StreamResponse]:
    """Decode an OpenAI-compatible SSE response into neutral stream events.

    This ports the Go client's streaming pipeline while keeping HTTP request
    lifecycle outside the protocol decoder.
    """
    settings = settings or ResponseSettings()
    if isinstance(body, str):
        reader = BytesIO(body.encode("utf-8"))
    elif isinstance(body, (bytes, bytearray)):
        reader = BytesIO(bytes(body))
    else:
        reader = body

    assembler = StreamAssembler(model, is_cancelled=is_cancelled)
    sse = SSEReader(reader)
    dsml = DSMLFilter(options)
    indexes = _StreamToolIndex()
    reasoning_details: list[Any] = []

    def flush_dsml(delta: Delta) -> None:
        reason = delta.finish_reason or assembler.last_finish_reason
        rest, calls = dsml.flush(recover_calls=reason in ("stop", "tool_calls"))
        delta.content += rest
        if not calls or delta.tool_calls or assembler.tool_call_count():
            return
        base = (1 << 20) + assembler.tool_call_count()
        delta.tool_calls.extend(
            ToolCallDelta(
                index=base + offset,
                id=call.id,
                type=call.type,
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for offset, call in enumerate(calls)
        )
        if delta.finish_reason == "stop":
            delta.finish_reason = "tool_calls"

    def finish(*, at_eof: bool) -> Iterator[StreamResponse]:
        tail = Delta()
        flush_dsml(tail)
        if tail.content or tail.tool_calls:
            yield from assembler.process(tail)
            if tail.tool_calls and assembler.last_finish_reason == "stop":
                assembler.last_finish_reason = "tool_calls"
        if reasoning_details:
            assembler.reasoning_metadata = {"reasoning_details": reasoning_details}
        if on_usage is not None:
            on_usage(assembler.usage)
        yield from (assembler.end_at_eof() if at_eof else assembler.end())

    while not assembler.aborted:
        try:
            event = sse.read_event()
        except EOFError:
            yield from finish(at_eof=True)
            return
        except Exception as exc:
            yield from assembler.fail(exc)
            return
        if event.done:
            yield from finish(at_eof=False)
            return
        if not event.data:
            continue

        if on_packet is not None:
            on_packet(event.data if isinstance(event.data, bytes) else event.data.encode("utf-8"))

        try:
            envelope = json.loads(event.data)
            if envelope is None:
                envelope = {}
            if not isinstance(envelope, dict):
                raise ValueError("expected an object")
            raw_error = envelope.get("error")
            if raw_error is not None:
                if not isinstance(raw_error, dict):
                    raise ValueError("error must be an object or null")
                error_message = _wire_string(raw_error.get("message"), "error.message")
                _wire_string(raw_error.get("type"), "error.type")
                if error_message:
                    yield from assembler.fail(ValueError(f"API stream error: {error_message}"))
                    return

            if "usage" in envelope and envelope["usage"] is not None:
                assembler.set_usage(
                    _normalize_openai_usage(envelope["usage"], settings.prompt_cache_accounting)
                )
            choices = envelope.get("choices")
            if choices is None:
                choices = []
            if not isinstance(choices, list):
                raise ValueError("choices must be an array")
            if not choices:
                continue
            choice = choices[0]
            if choice is None:
                choice = {}
            if not isinstance(choice, dict):
                raise ValueError("choice must be an object")
            _wire_int(choice.get("index"), "choice.index")
            finish_reason = _wire_string(choice.get("finish_reason"), "choice.finish_reason")
            raw_delta = choice.get("delta")
            if raw_delta is None:
                raw_delta = {}
            if not isinstance(raw_delta, dict):
                raise ValueError("choice.delta must be an object")

            content_raw = json.dumps(raw_delta.get("content"), separators=(",", ":"), ensure_ascii=False)
            content, typed_reasoning = decode_message_content(content_raw)
            reasoning = _reasoning_text(raw_delta, settings.reasoning_fields, typed_reasoning)
            content += _wire_string(raw_delta.get("refusal"), "delta.refusal")
            delta = Delta(
                reasoning=reasoning,
                content=dsml.feed(content),
                finish_reason=finish_reason,
            )

            raw_details = raw_delta.get("reasoning_details")
            if isinstance(raw_details, list):
                reasoning_details.extend(raw_details)

            calls, metadata = _decode_stream_tool_calls(
                raw_delta.get("tool_calls"), indexes, settings.tool_call_extra_fields
            )
            delta.tool_calls = calls
            for index, fields in metadata:
                assembler.set_tool_call_metadata(index, fields)
            if delta.finish_reason:
                flush_dsml(delta)
            yield from assembler.process(delta)
        except Exception as exc:
            message = str(exc)
            if message.startswith("decode stream chunk:") or message.startswith("decode tool call"):
                error = ValueError(message)
            elif isinstance(exc, (json.JSONDecodeError, UnicodeDecodeError)):
                error = ValueError(f"decode stream chunk: {exc}")
            else:
                error = ValueError(f"decode stream chunk: {exc}")
            yield from assembler.fail(error)
            return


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
