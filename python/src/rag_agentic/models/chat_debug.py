"""Chat decorators and record builders for the opt-in LLM debug log."""

from __future__ import annotations

from threading import Event, Lock
import os
import time
from typing import Iterator, Mapping

from rag_agentic.models.api import ChatResponse, LLMToolCall, Message, Options, TokenUsage
from rag_agentic.models.llm_debug import (
    LLMCallRecord,
    LLMMessage,
    LLMDebugLogger,
    LLMToolCallInfo,
    RecordSection,
    format_messages,
    format_tool_calls,
    request_id_context,
)
from rag_agentic.models.stream import ResponseType, StreamResponse


_logger_cache: dict[tuple[str, str], LLMDebugLogger] = {}
_logger_cache_lock = Lock()


def get_default_llm_debug_logger(
    environ: Mapping[str, str] | None = None,
) -> LLMDebugLogger:
    env = os.environ if environ is None else environ
    key = (env.get("LLM_DEBUG_LOG", ""), env.get("LOG_PATH", ""))
    with _logger_cache_lock:
        logger = _logger_cache.get(key)
        if logger is None:
            logger = LLMDebugLogger.from_environment(env)
            _logger_cache[key] = logger
        return logger


def _message_tool_call(call) -> LLMToolCallInfo:
    return LLMToolCallInfo(
        id=call.id,
        func_name=call.function.name,
        arguments=call.function.arguments,
    )


def build_llm_messages(messages: list[Message]) -> list[LLMMessage]:
    output = []
    for message in messages:
        content = message.content
        if content == "" and message.multi_content:
            parts = []
            for part in message.multi_content:
                if part.type == "text":
                    parts.append(part.text)
                elif part.type == "image_url" and part.image_url is not None:
                    parts.append(f"[image_url: {_truncate_for_debug(part.image_url.url, 120)}]")
            content = "\n".join(parts)
        output.append(
            LLMMessage(
                role=message.role,
                content=content,
                name=message.name,
                tool_call_id=message.tool_call_id,
                images=list(message.images),
                tool_calls=[_message_tool_call(call) for call in message.tool_calls],
            )
        )
    return output


def _truncate_for_debug(value: str, max_runes: int) -> str:
    if len(value) <= max_runes:
        return value
    return f"{value[:max_runes]}...({len(value)} chars)"


def build_options_section(options: Options | None) -> str:
    if options is None:
        return ""
    parts = [f"Temperature={options.temperature:.2f}"]
    if options.top_p > 0:
        parts.append(f"TopP={options.top_p:.2f}")
    if (budget := options.completion_budget()) > 0:
        parts.append(f"CompletionBudget={budget}")
    if options.frequency_penalty > 0:
        parts.append(f"FrequencyPenalty={options.frequency_penalty:.2f}")
    if options.presence_penalty > 0:
        parts.append(f"PresencePenalty={options.presence_penalty:.2f}")
    if options.tool_choice:
        parts.append(f"ToolChoice={options.tool_choice}")
    if options.format:
        parts.append("ResponseFormat=json_object")
    return ", ".join(parts)


def build_tools_section(options: Options | None) -> str:
    if options is None or not options.tools:
        return ""
    return "\n".join(
        f"- {tool.function.name}: {tool.function.description}"
        for tool in options.tools
    )


def build_response_tool_calls(calls: list[LLMToolCall]) -> list[LLMToolCallInfo]:
    return [_message_tool_call(call) for call in calls]


def usage_string(usage: TokenUsage) -> str:
    return (
        f"Prompt: {usage.prompt_tokens}, Completion: {usage.completion_tokens}, "
        f"Total: {usage.total_tokens}, CacheRead: {usage.cache_read_tokens}, "
        f"CacheWrite: {usage.cache_write_tokens}, CacheMiss: {usage.cache_miss_tokens}, "
        f"CacheStatus: {usage.cache_status}"
    )


def _messages_section(messages: list[Message]) -> RecordSection:
    return RecordSection("Messages", format_messages(build_llm_messages(messages)))


def _append_request_sections(
    sections: list[RecordSection], messages: list[Message], options: Options | None
) -> None:
    sections.append(_messages_section(messages))
    if content := build_options_section(options):
        sections.append(RecordSection("Options", content))
    if content := build_tools_section(options):
        sections.append(RecordSection("Tools", content))


def build_chat_record(
    model: str,
    messages: list[Message],
    options: Options | None,
    response: ChatResponse | None,
    error: BaseException | None,
    duration_seconds: float,
) -> LLMCallRecord:
    record = LLMCallRecord("Chat", model, duration_seconds)
    _append_request_sections(record.sections, messages, options)
    if response is not None:
        response_parts = []
        if response.content:
            response_parts.append(f"[assistant]\n{response.content}\n")
        tool_calls = format_tool_calls(build_response_tool_calls(response.tool_calls))
        if tool_calls:
            response_parts.append(tool_calls)
        if response_parts:
            record.sections.append(RecordSection("Response", "".join(response_parts)))
        record.sections.append(RecordSection("Usage", usage_string(response.usage)))
    if error is not None:
        record.error = str(error)
    return record


def build_stream_record(
    model: str,
    messages: list[Message],
    options: Options | None,
    content: str,
    tool_calls: list[LLMToolCall],
    usage: TokenUsage | None,
    error: BaseException | str | None,
    duration_seconds: float,
) -> LLMCallRecord:
    record = LLMCallRecord("Chat Stream", model, duration_seconds)
    _append_request_sections(record.sections, messages, options)
    response_parts = []
    if content:
        response_parts.append(f"[assistant]\n{content}\n")
    tool_text = format_tool_calls(build_response_tool_calls(tool_calls))
    if tool_text:
        response_parts.append(tool_text)
    if response_parts:
        record.sections.append(RecordSection("Response", "".join(response_parts)))
    if usage is not None:
        record.sections.append(RecordSection("Usage", usage_string(usage)))
    if error is not None:
        record.error = str(error)
    return record


class ChatDebugClient:
    """Wrap a protocol client and record completed chat calls when enabled."""

    def __init__(self, inner, logger: LLMDebugLogger | None = None):
        self._inner = inner
        self._logger = logger or get_default_llm_debug_logger()

    @property
    def inner(self):
        return self._inner

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def output_limit(self, options: Options | None = None) -> int:
        resolve = getattr(self._inner, "output_limit", None)
        if callable(resolve):
            return resolve(options)
        return options.completion_budget() if options is not None else 0

    def chat(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> ChatResponse:
        started = time.monotonic()
        response = None
        error = None
        try:
            if cancellation_event is None:
                response = self._inner.chat(messages, options)
            else:
                response = self._inner.chat(
                    messages, options, cancellation_event=cancellation_event
                )
            return response
        except Exception as exc:
            error = exc
            raise
        finally:
            self._logger.log(
                build_chat_record(
                    self.get_model_name(), messages, options, response, error,
                    time.monotonic() - started,
                )
            )

    def chat_stream(
        self, messages: list[Message], options: Options | None = None,
        *, cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse] | None:
        started = time.monotonic()
        try:
            if cancellation_event is None:
                stream = self._inner.chat_stream(messages, options)
            else:
                stream = self._inner.chat_stream(
                    messages, options, cancellation_event=cancellation_event
                )
        except Exception as exc:
            self._logger.log(
                build_stream_record(
                    self.get_model_name(), messages, options, "", [], None, exc,
                    time.monotonic() - started,
                )
            )
            raise
        if stream is None:
            return None
        return self._record_stream(
            stream, messages, options, started
        )

    def _record_stream(self, stream, messages, options, started):
        content: list[str] = []
        tool_calls: list[LLMToolCall] = []
        usage: TokenUsage | None = None
        stream_error: str | None = None
        completed = False
        try:
            for response in stream:
                if response.response_type == ResponseType.ANSWER and response.content:
                    content.append(response.content)
                if response.response_type == ResponseType.ERROR:
                    stream_error = response.content
                if response.usage is not None:
                    usage = response.usage
                if response.tool_calls:
                    tool_calls = response.tool_calls
                yield response
            completed = True
        except Exception as exc:
            stream_error = str(exc)
            raise
        finally:
            # Go's forwarding goroutine records only after its source channel closes.
            # An abandoned Python iterator has not completed that equivalent lifecycle.
            if completed or stream_error is not None:
                self._logger.log(
                    build_stream_record(
                        self.get_model_name(), messages, options, "".join(content),
                        tool_calls, usage, stream_error, time.monotonic() - started,
                    )
                )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


__all__ = ["ChatDebugClient", "request_id_context"]
