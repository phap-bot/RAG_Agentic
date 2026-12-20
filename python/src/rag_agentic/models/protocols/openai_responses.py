"""OpenAI Responses request mapping and response decoding.

Ported from Tencent/WeKnora's
``internal/models/api/openairesponses/{request.go,client.go}`` (see LICENSE).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, BinaryIO, Callable, Iterator, Mapping

from rag_agentic.models.api import (
    CACHE_RETENTION_NONE,
    CACHE_RETENTION_LONG,
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    Options,
    REASONING_OFF,
    StorageImageReader,
    ThinkingLevelMap,
    TokenUsage,
    clamp_prompt_cache_key,
    merge_extra_body,
    neutralize_message_special_tokens,
    reasoning_effort_enabled,
    reasoning_effort_graded,
    resolve_cache_retention,
    resolve_image_url_for_llm,
)
from rag_agentic.models.sse import SSEReader
from rag_agentic.models.stream import (
    Delta,
    StreamAssembler,
    StreamResponse,
    ToolCallDelta,
)


REASONING_METADATA_KEY = "openai_responses_reasoning"
TOOL_CALL_ITEM_ID_KEY = "openai_responses_item_id"
MIN_MAX_OUTPUT_TOKENS = 16


@dataclass
class OpenAIResponsesSettings:
    supports_developer_role: bool = True
    supports_max_output_tokens: bool = True
    supports_reasoning_summary: bool = True
    supports_encrypted_reasoning: bool = True
    supports_store: bool = True
    supports_temperature: bool = True
    prompt_cache_key: bool = True
    supports_long_cache_retention: bool = True
    supports_parallel_tool_calls: bool = True
    extra_body: Mapping[str, Any] = field(default_factory=dict)


def output_limit(
    options: Options | None, settings: OpenAIResponsesSettings | None = None
) -> int:
    """Return the effective max_output_tokens value, or zero when omitted."""
    settings = settings or OpenAIResponsesSettings()
    if options is None or not settings.supports_max_output_tokens:
        return 0
    budget = options.completion_budget()
    return max(budget, MIN_MAX_OUTPUT_TOKENS) if budget > 0 else 0


def build_request_body(
    messages: list[Message],
    options: Options | None,
    *,
    model: str,
    settings: OpenAIResponsesSettings | None = None,
    thinking_levels: ThinkingLevelMap | None = None,
    reasoning: bool = False,
    stream: bool = False,
    session_id: str = "",
    image_resolver: StorageImageReader | None = None,
) -> dict[str, Any]:
    """Build a Responses API request while retaining provider metadata for replay."""
    settings = settings or OpenAIResponsesSettings()
    thinking_levels = thinking_levels or ThinkingLevelMap()
    instructions, input_items = _convert_messages(messages, image_resolver)
    if options is not None and options.runtime_notice:
        input_items.append(
            {
                "type": "message",
                "role": "developer",
                "content": options.runtime_notice,
            }
        )

    body: dict[str, Any] = {"model": model, "input": input_items}
    if instructions:
        body["instructions"] = instructions
    if stream:
        body["stream"] = True
    if settings.supports_store:
        body["store"] = False

    if options is not None:
        _apply_sampling(body, options, settings, reasoning)
        budget = output_limit(options, settings)
        if budget > 0:
            body["max_output_tokens"] = budget
        _apply_tools(body, options, settings)
        if options.format not in (None, "", b""):
            body["text"] = {"format": {"type": "json_object"}}
            _append_to_last_user_text(
                input_items, _format_schema_suffix(options.format)
            )
        retention = resolve_cache_retention(options)
        if settings.prompt_cache_key and retention != CACHE_RETENTION_NONE:
            key = clamp_prompt_cache_key(options.prompt_cache_key or session_id)
            if key:
                body["prompt_cache_key"] = key
                if (
                    retention == CACHE_RETENTION_LONG
                    and settings.supports_long_cache_retention
                ):
                    body["prompt_cache_retention"] = "24h"

    _apply_reasoning(body, options, settings, thinking_levels, reasoning)
    merge_extra_body(
        body, settings.extra_body or {}, options is not None and options.isolated
    )
    return body


def _convert_messages(
    messages: list[Message], image_resolver: StorageImageReader | None
) -> tuple[str, list[dict[str, Any]]]:
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for original in messages:
        message = neutralize_message_special_tokens(original)
        if message.role == "system":
            if message.content:
                instructions.append(message.content)
        elif message.role == "assistant":
            items.extend(_assistant_items(message))
        elif message.role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id,
                    "output": message.content,
                }
            )
        else:
            items.append(
                {
                    "type": "message",
                    "role": "user",
                    "content": _user_content(message, image_resolver),
                }
            )
    return "\n\n".join(instructions), items


def _user_content(message: Message, image_resolver: StorageImageReader | None) -> Any:
    if message.multi_content:
        parts: list[dict[str, Any]] = []
        for part in message.multi_content:
            if part.type == "text":
                parts.append({"type": "input_text", "text": part.text})
            elif part.type == "image_url" and part.image_url is not None:
                image: dict[str, Any] = {
                    "type": "input_image",
                    "image_url": resolve_image_url_for_llm(
                        part.image_url.url, image_resolver
                    ),
                }
                if part.image_url.detail:
                    image["detail"] = part.image_url.detail
                parts.append(image)
        return parts
    if message.images:
        parts = [
            {
                "type": "input_image",
                "image_url": resolve_image_url_for_llm(url, image_resolver),
            }
            for url in message.images
        ]
        parts.append({"type": "input_text", "text": message.content})
        return parts
    return message.content


def _assistant_items(message: Message) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    raw_reasoning = message.reasoning_metadata.get(REASONING_METADATA_KEY)
    reasoning_items = _decode_reasoning_items(raw_reasoning)
    items.extend(item for item in reasoning_items if item is not None)

    if message.content or not message.tool_calls:
        items.append(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": message.content}],
            }
        )
    for tool_call in message.tool_calls:
        item: dict[str, Any] = {
            "type": "function_call",
            "call_id": tool_call.id,
            "name": tool_call.function.name,
            "arguments": tool_call.function.arguments,
        }
        item_id = tool_call.provider_metadata.get(TOOL_CALL_ITEM_ID_KEY)
        if isinstance(item_id, bytes):
            try:
                item_id = json.loads(item_id)
            except (json.JSONDecodeError, UnicodeDecodeError):
                item_id = None
        if item_id is not None:
            item["id"] = item_id
        items.append(item)
    return items


def _decode_reasoning_items(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return []
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    return raw if isinstance(raw, list) else []


def _apply_sampling(
    body: dict[str, Any],
    options: Options,
    settings: OpenAIResponsesSettings,
    reasoning: bool,
) -> None:
    if not settings.supports_temperature or reasoning:
        return
    if options.isolated:
        body["temperature"] = 0.0
    elif options.temperature > 0:
        body["temperature"] = options.temperature
    if options.top_p > 0:
        body["top_p"] = options.top_p


def _apply_tools(
    body: dict[str, Any], options: Options, settings: OpenAIResponsesSettings
) -> None:
    if not options.tools:
        return
    tools: list[dict[str, Any]] = []
    for tool in options.tools:
        entry: dict[str, Any] = {
            "type": tool.type or "function",
            "name": tool.function.name,
            "description": tool.function.description,
        }
        if tool.function.parameters is not None:
            entry["parameters"] = tool.function.parameters
        tools.append(entry)
    body["tools"] = tools
    if (
        options.parallel_tool_calls is not None
        and settings.supports_parallel_tool_calls
    ):
        body["parallel_tool_calls"] = options.parallel_tool_calls
    if options.tool_choice in ("none", "required", "auto"):
        body["tool_choice"] = options.tool_choice
    elif options.tool_choice:
        body["tool_choice"] = {"type": "function", "name": options.tool_choice}


def _apply_reasoning(
    body: dict[str, Any],
    options: Options | None,
    settings: OpenAIResponsesSettings,
    levels: ThinkingLevelMap,
    reasoning_model: bool,
) -> None:
    if options is not None:
        level, requested = options.reasoning()
        if requested and reasoning_effort_enabled(level):
            reasoning: dict[str, Any] = {}
            if reasoning_effort_graded(level):
                level = levels.clamp(level)
            if reasoning_effort_graded(level):
                reasoning["effort"] = levels.value(level)
            if settings.supports_reasoning_summary:
                reasoning["summary"] = "auto"
            if reasoning:
                body["reasoning"] = reasoning
        elif requested and level == REASONING_OFF:
            off_value = levels.values.get(REASONING_OFF)
            if off_value:
                body["reasoning"] = {"effort": off_value}
    if reasoning_model and settings.supports_encrypted_reasoning:
        body["include"] = ["reasoning.encrypted_content"]


def _format_schema_suffix(schema: Any) -> str:
    if isinstance(schema, bytes):
        text = schema.decode("utf-8")
    elif isinstance(schema, str):
        text = schema
    else:
        text = json.dumps(schema, separators=(",", ":"), ensure_ascii=False)
    return f"\nUse this JSON schema: {text}"


def _append_to_last_user_text(items: list[dict[str, Any]], suffix: str) -> bool:
    for item in reversed(items):
        if item.get("type") != "message" or item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            item["content"] = content + suffix
            return True
        if isinstance(content, list):
            for part in reversed(content):
                if part.get("type") == "input_text":
                    part["text"] = part.get("text", "") + suffix
                    return True
            content.append({"type": "input_text", "text": suffix.removeprefix("\n")})
            return True
        return False
    return False


def parse_response(raw: bytes | str) -> ChatResponse:
    """Decode one Responses API envelope into the protocol-neutral response."""
    try:
        envelope = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError(f"decode response: {exc}") from exc
    if envelope is None:
        envelope = {}
    if not isinstance(envelope, dict):
        raise ValueError("decode response: expected an object")
    _validate_response(envelope, "response")
    error = envelope.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise ValueError("decode response: error must be an object or null")
        message = _string(error.get("message"), "error.message")
        if message:
            raise ValueError(f"API error: {message}")
    status = _string(envelope.get("status"), "status")
    if status == "failed":
        raise ValueError("API error: response failed")

    raw_output = envelope.get("output") or []
    if not isinstance(raw_output, list):
        raise ValueError("decode response: output must be an array")
    content: list[str] = []
    reasoning: list[str] = []
    reasoning_items: list[dict[str, Any]] = []
    calls: list[LLMToolCall] = []
    for raw_item in raw_output:
        item = _decode_item(raw_item)
        item_type = _string(item.get("type"), "output.type")
        if item_type == "message":
            content.append(_item_text(item))
        elif item_type == "function_call":
            call_id = _string(item.get("call_id"), "output.call_id")
            name = _string(item.get("name"), "output.name")
            arguments = _string(item.get("arguments"), "output.arguments")
            call: dict[str, Any] = (
                {TOOL_CALL_ITEM_ID_KEY: item["id"]}
                if item.get("id") is not None
                else {}
            )
            calls.append(
                LLMToolCall(
                    id=call_id,
                    type="function",
                    function=FunctionCall(name=name, arguments=arguments),
                    provider_metadata=call,
                )
            )
        elif item_type == "reasoning":
            summary = _item_summary(item)
            if summary:
                reasoning.append(summary)
            reasoning_items.append(item)

    incomplete = envelope.get("incomplete_details")
    if incomplete is not None and not isinstance(incomplete, dict):
        raise ValueError(
            "decode response: incomplete_details must be an object or null"
        )
    finish_reason = _finish_reason(status, incomplete, bool(calls))
    usage = _parse_usage(envelope.get("usage"))
    return ChatResponse(
        content="".join(content),
        reasoning_content="\n".join(reasoning),
        reasoning_metadata=(
            {REASONING_METADATA_KEY: reasoning_items} if reasoning_items else {}
        ),
        tool_calls=calls,
        finish_reason=finish_reason,
        usage=usage,
    )


def _decode_item(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("decode output item: expected an object")
    _validate_output_item(raw)
    return raw


def _validate_output_item(item: Mapping[str, Any]) -> None:
    for name in ("type", "status", "role", "call_id", "name", "arguments"):
        _string(item.get(name), f"output.{name}")
    for name in ("content", "summary"):
        parts = item.get(name)
        if parts is None:
            continue
        if not isinstance(parts, list):
            raise ValueError(f"decode output item: {name} must be an array")
        for part in parts:
            if not isinstance(part, dict):
                raise ValueError(f"decode output item: {name} part must be an object")
            _string(part.get("type"), f"{name}.type")
            _string(part.get("text"), f"{name}.text")
            _string(part.get("refusal"), f"{name}.refusal")


def _validate_response(response: Mapping[str, Any], prefix: str) -> None:
    _string(response.get("id"), f"{prefix}.id")
    _string(response.get("status"), f"{prefix}.status")
    details = response.get("incomplete_details")
    if details is not None:
        if not isinstance(details, dict):
            raise ValueError(
                f"decode {prefix}: incomplete_details must be an object or null"
            )
        _string(details.get("reason"), "incomplete_details.reason")
    output = response.get("output")
    if output is not None:
        if not isinstance(output, list):
            raise ValueError(f"decode {prefix}: output must be an array")
        # Output elements are raw JSON in the Go envelope and are decoded only
        # when consumed. Keep them untouched here to match that boundary.
    usage = response.get("usage")
    if usage is not None:
        _parse_usage(usage)
    error = response.get("error")
    if error is not None:
        if not isinstance(error, dict):
            raise ValueError(f"decode {prefix}: error must be an object or null")
        _string(error.get("message"), "error.message")


def _item_text(item: Mapping[str, Any]) -> str:
    content = item.get("content") or []
    if not isinstance(content, list):
        raise ValueError("decode output item: content must be an array")
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("decode output item: content part must be an object")
        part_type = _string(part.get("type"), "content.type")
        if part_type == "output_text":
            parts.append(_string(part.get("text"), "content.text"))
        elif part_type == "refusal":
            parts.append(_string(part.get("refusal"), "content.refusal"))
    return "".join(parts)


def _item_summary(item: Mapping[str, Any]) -> str:
    summary = item.get("summary") or []
    if not isinstance(summary, list):
        raise ValueError("decode output item: summary must be an array")
    texts: list[str] = []
    for part in summary:
        if not isinstance(part, dict):
            raise ValueError("decode output item: summary part must be an object")
        text = _string(part.get("text"), "summary.text")
        if text:
            texts.append(text)
    return "\n".join(texts)


def _parse_usage(raw: Any) -> TokenUsage:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("decode response: usage must be an object or null")
    input_tokens = _integer(raw.get("input_tokens"), "usage.input_tokens")
    output_tokens = _integer(raw.get("output_tokens"), "usage.output_tokens")
    total_tokens = _integer(raw.get("total_tokens"), "usage.total_tokens")
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens
    usage = TokenUsage(
        prompt_tokens=input_tokens,
        completion_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    details = raw.get("input_tokens_details")
    if details is not None:
        if not isinstance(details, dict):
            raise ValueError(
                "decode response: usage.input_tokens_details must be an object or null"
            )
        cached = _integer(
            details.get("cached_tokens"), "usage.input_tokens_details.cached_tokens"
        )
        usage.set_prompt_cache_usage(cached, 0, max(0, input_tokens - cached), True)
    else:
        usage.set_prompt_cache_usage(0, 0, 0, False)
    return usage


def _finish_reason(
    status: str, details: Mapping[str, Any] | None, has_tool_calls: bool
) -> str:
    if status == "incomplete" and details is not None:
        reason = _string(details.get("reason"), "incomplete_details.reason")
        if reason == "max_output_tokens":
            return "length"
        if reason == "content_filter":
            return "content_filter"
    return "tool_calls" if has_tool_calls else "stop"


def _string(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    raise ValueError(f"decode response: {field_name} must be a string")


def _integer(value: Any, field_name: str) -> int:
    if value is None:
        return 0
    if type(value) is int and -(1 << 63) <= value < (1 << 63):
        return value
    raise ValueError(
        f"decode response: {field_name} must be an integer in Go's 64-bit range"
    )


@dataclass
class _StreamState:
    tool_index: dict[str, int] = field(default_factory=dict)
    call_items: dict[str, str] = field(default_factory=dict)
    args_seen: dict[str, bool] = field(default_factory=dict)
    terminal_arguments: dict[int, str] = field(default_factory=dict)
    reasoning_items: list[dict[str, Any]] = field(default_factory=list)

    def index_for(self, item_id: str) -> int:
        index = self.tool_index.get(item_id)
        if index is None:
            index = len(self.tool_index)
            self.tool_index[item_id] = index
        return index


def process_stream(
    reader: BinaryIO,
    *,
    model: str,
    is_cancelled: Callable[[], bool] | None = None,
    on_packet: Callable[[bytes], None] | None = None,
    on_usage: Callable[[TokenUsage], None] | None = None,
) -> Iterator[StreamResponse]:
    """Decode Responses SSE events and assemble neutral chat stream events."""
    assembler = StreamAssembler(model, is_cancelled=is_cancelled)
    sse = SSEReader(reader)
    state = _StreamState()

    while not assembler.aborted:
        try:
            event = sse.read_event()
        except EOFError:
            _apply_terminal_arguments(assembler, state)
            _set_reasoning_metadata(assembler, state.reasoning_items)
            yield from assembler.end_at_eof()
            return
        except Exception as exc:
            yield from assembler.fail(exc)
            return

        if event.done:
            _apply_terminal_arguments(assembler, state)
            _set_reasoning_metadata(assembler, state.reasoning_items)
            yield from assembler.end_at_eof()
            return
        if not event.data:
            continue
        if on_packet is not None:
            on_packet(event.data)
        try:
            decoded = json.loads(event.data)
            if not isinstance(decoded, dict):
                raise ValueError("decode stream chunk: expected an object")
            event_type = _string(decoded.get("type"), "stream.type")
            output_index = _integer(decoded.get("output_index"), "stream.output_index")
            delta = _string(decoded.get("delta"), "stream.delta")
            item_id = _string(decoded.get("item_id"), "stream.item_id")
            summary_index = _integer(
                decoded.get("summary_index"), "stream.summary_index"
            )
            raw_response = decoded.get("response")
            if raw_response is not None:
                if not isinstance(raw_response, dict):
                    raise ValueError("response must be an object or null")
                _validate_response(raw_response, "stream response")
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as exc:
            yield from assembler.fail(ValueError(f"decode stream chunk: {exc}"))
            return

        if event_type in ("response.output_text.delta", "response.refusal.delta"):
            if delta:
                yield from assembler.process(Delta(content=delta))
        elif event_type in (
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
        ):
            if delta:
                yield from assembler.process(Delta(reasoning=delta))
        elif event_type == "response.reasoning_summary_part.added":
            if summary_index > 0:
                yield from assembler.process(Delta(reasoning="\n"))
        elif event_type == "response.output_item.added":
            try:
                item = _stream_item(decoded.get("item"))
            except ValueError as exc:
                yield from assembler.fail(exc)
                return
            if item is None or item.get("type") != "function_call":
                continue
            key = _stream_item_id(item, output_index)
            call_id = _string(item.get("call_id"), "output.call_id")
            if call_id:
                state.call_items[call_id] = key
            index = state.index_for(key)
            yield from assembler.process(
                Delta(
                    tool_calls=[
                        ToolCallDelta(
                            index=index,
                            id=call_id,
                            type="function",
                            name=_string(item.get("name"), "output.name"),
                        )
                    ]
                )
            )
            assembler.set_tool_call_metadata(index, _tool_call_metadata(item))
        elif event_type == "response.function_call_arguments.delta":
            if not delta:
                continue
            key = _event_key(item_id, output_index)
            state.args_seen[key] = True
            yield from assembler.process(
                Delta(
                    tool_calls=[
                        ToolCallDelta(index=state.index_for(key), arguments=delta)
                    ]
                )
            )
        elif event_type == "response.output_item.done":
            try:
                item = _stream_item(decoded.get("item"))
            except ValueError as exc:
                yield from assembler.fail(exc)
                return
            if item is None:
                continue
            if item.get("type") == "reasoning":
                state.reasoning_items.append(item)
            elif item.get("type") == "function_call":
                try:
                    yield from _complete_tool_call(assembler, state, item, output_index)
                except ValueError as exc:
                    yield from assembler.fail(exc)
                    return
        elif event_type in ("response.completed", "response.incomplete"):
            try:
                yield from _complete_stream(
                    assembler,
                    state,
                    decoded.get("response"),
                    event_type == "response.incomplete",
                    on_usage,
                )
            except ValueError as exc:
                yield from assembler.fail(exc)
            return
        elif event_type == "response.failed":
            response = decoded.get("response")
            message = "response failed"
            if response is not None:
                if not isinstance(response, dict):
                    yield from assembler.fail(
                        ValueError(
                            "decode stream chunk: response must be an object or null"
                        )
                    )
                    return
                error = response.get("error")
                if error is not None:
                    if not isinstance(error, dict):
                        yield from assembler.fail(
                            ValueError(
                                "decode stream chunk: response.error must be an object or null"
                            )
                        )
                        return
                    message = (
                        _string(error.get("message"), "response.error.message")
                        or message
                    )
            yield from assembler.fail(ValueError(f"API stream error: {message}"))
            return
        elif event_type == "error":
            message = (
                _string(decoded.get("message"), "stream.message") or "unknown error"
            )
            yield from assembler.fail(ValueError(f"API stream error: {message}"))
            return


def _stream_item(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    return _decode_item(raw)


def _stream_item_id(item: Mapping[str, Any], output_index: int) -> str:
    item_id = item.get("id")
    return _event_key(item_id if isinstance(item_id, str) else "", output_index)


def _event_key(item_id: str, output_index: int) -> str:
    return item_id or f"output_index:{output_index}"


def _tool_call_metadata(item: Mapping[str, Any]) -> dict[str, Any]:
    item_id = item.get("id")
    return {TOOL_CALL_ITEM_ID_KEY: item_id} if item_id is not None else {}


def _complete_tool_call(
    assembler: StreamAssembler,
    state: _StreamState,
    item: Mapping[str, Any],
    output_index: int,
) -> Iterator[StreamResponse]:
    call_id = _string(item.get("call_id"), "output.call_id")
    item_key = state.call_items.get(call_id, "")
    if not item_key:
        item_key = _stream_item_id(item, output_index)
        if item_key not in state.tool_index:
            fallback = _event_key("", output_index)
            if fallback in state.tool_index:
                item_key = fallback
    if call_id:
        state.call_items[call_id] = item_key
    index = state.index_for(item_key)
    arguments = _string(item.get("arguments"), "output.arguments")
    if arguments:
        if state.args_seen.get(item_key, False):
            state.terminal_arguments[index] = arguments
            arguments = ""
        else:
            state.args_seen[item_key] = True
    yield from assembler.process(
        Delta(
            tool_calls=[
                ToolCallDelta(
                    index=index,
                    id=call_id,
                    type="function",
                    name=_string(item.get("name"), "output.name"),
                    arguments=arguments,
                )
            ]
        )
    )
    assembler.set_tool_call_metadata(index, _tool_call_metadata(item))


def _apply_terminal_arguments(assembler: StreamAssembler, state: _StreamState) -> None:
    if not state.terminal_arguments:
        return
    calls = assembler.ordered_tool_calls() or []
    changed = False
    for index, arguments in state.terminal_arguments.items():
        if index < len(calls) and calls[index].function.arguments != arguments:
            calls[index].function.arguments = arguments
            changed = True
    if changed:
        assembler.replace_tool_calls(calls)


def _set_reasoning_metadata(
    assembler: StreamAssembler, items: list[dict[str, Any]]
) -> None:
    assembler.reasoning_metadata = {REASONING_METADATA_KEY: items} if items else {}


def _complete_stream(
    assembler: StreamAssembler,
    state: _StreamState,
    raw_response: Any,
    incomplete: bool,
    on_usage: Callable[[TokenUsage], None] | None,
) -> Iterator[StreamResponse]:
    response: Mapping[str, Any] | None = None
    usage_to_log: TokenUsage | None = None
    if raw_response is not None:
        if not isinstance(raw_response, dict):
            raise ValueError("decode stream chunk: response must be an object or null")
        response = raw_response
        raw_usage = response.get("usage")
        if raw_usage is not None:
            usage_to_log = _parse_usage(raw_usage)
            assembler.set_usage(usage_to_log)
        output = response.get("output") or []
        if not isinstance(output, list):
            raise ValueError("decode stream chunk: response.output must be an array")
        need_reasoning = not state.reasoning_items
        for output_index, raw_item in enumerate(output):
            item = _decode_item(raw_item)
            if item.get("type") == "function_call":
                yield from _complete_tool_call(assembler, state, item, output_index)
            elif item.get("type") == "reasoning" and need_reasoning:
                state.reasoning_items.append(item)

    if usage_to_log is not None and on_usage is not None:
        on_usage(usage_to_log)

    _apply_terminal_arguments(assembler, state)
    status = _string(response.get("status") if response else "", "response.status")
    details = response.get("incomplete_details") if response else None
    if details is not None and not isinstance(details, dict):
        raise ValueError(
            "decode stream chunk: incomplete_details must be an object or null"
        )
    finish_reason = _finish_reason(status, details, assembler.tool_call_count() > 0)
    if incomplete and finish_reason in ("stop", "tool_calls"):
        finish_reason = "length"
    yield from assembler.process(Delta(finish_reason=finish_reason))
    _set_reasoning_metadata(assembler, state.reasoning_items)
    yield from assembler.end()
