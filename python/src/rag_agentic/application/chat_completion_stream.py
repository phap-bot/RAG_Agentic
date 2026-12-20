"""Turn provider chat chunks into request-scoped knowledge-chat events.

Ports Tencent/WeKnora's ``PluginChatCompletionStream`` consumer loop (see the
repository LICENSE). Provider protocol framing stays in ``models.stream``;
this layer handles model-context decoding, event boundaries, truncation,
usage trailers, and cancellation.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import Event
from typing import Any, Mapping, Protocol
from uuid import uuid4

from rag_agentic.application.chat_completion import (
    ChatCompletionConfig,
    build_chat_options,
    encode_model_messages,
    prompt_prefix_fingerprint,
)
from rag_agentic.models.api import Message, Options, TokenUsage
from rag_agentic.models.chat_langfuse import llm_call_metadata, llm_usage_attribution
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.stream import FinishReasonIncomplete, ResponseType, StreamResponse


EMPTY_TRUNCATED_ANSWER_FALLBACK = (
    "Sorry, this answer hit the model's per-response output limit "
    "before any text was produced. Try narrowing the question, or raise max_completion_tokens."
)
STREAM_ENDED_EARLY_ERROR = (
    "the model's response ended before it finished (connection interrupted)"
)


@dataclass(frozen=True, slots=True)
class ChatCompletionStreamEvent:
    """One thought, answer, or error event yielded by a knowledge chat turn."""

    id: str
    type: str
    session_id: str
    content: str = ""
    done: bool = False
    truncated: bool = False
    usage: TokenUsage | None = None
    data: Mapping[str, Any] = field(default_factory=dict)


class StreamingChatClient(Protocol):
    def chat_stream(
        self,
        messages: Sequence[Message],
        options: Options,
        *,
        cancellation_event: Event | None = None,
    ) -> Iterator[StreamResponse] | None: ...


class StreamingChatModelService(Protocol):
    def get_chat_model(self, tenant_id: int, model_id: str) -> StreamingChatClient: ...


def is_length_finish_reason(reason: str) -> bool:
    """Match Go's chat-pipeline length-stop vocabulary exactly."""
    return reason.strip().lower() in {"length", "max_tokens", "max_output_tokens"}


def start_knowledge_chat_stream(
    model_service: StreamingChatModelService,
    tenant_id: int,
    model_id: str,
    session_id: str,
    config: ChatCompletionConfig,
    messages: Sequence[Message],
    *,
    model_context: ModelContextRegistry | None = None,
    cancellation_event: Event | None = None,
) -> Iterator[ChatCompletionStreamEvent]:
    """Resolve/start the model call immediately, then yield decoded events.

    Errors while resolving the model or starting its stream are raised to the
    caller. Provider errors emitted as stream chunks become ``error`` events.
    Closing the returned iterator closes the provider iterator when supported.
    """
    registry = model_context or ModelContextRegistry()
    model = model_service.get_chat_model(tenant_id, model_id)
    options = build_chat_options(config, session_id)
    encoded = encode_model_messages(messages, registry)
    fingerprint = prompt_prefix_fingerprint(encoded, options)
    with llm_call_metadata("knowledge_qa", fingerprint):
        stream = model.chat_stream(
            encoded,
            options,
            cancellation_event=cancellation_event,
        )
    if stream is None:
        raise RuntimeError("chat stream returned nil channel")
    return _consume_stream(
        _with_call_metadata(stream, "knowledge_qa", fingerprint, session_id),
        session_id=session_id,
        registry=registry,
        cancellation_event=cancellation_event,
    )


def _with_call_metadata(stream, purpose: str, fingerprint: str, session_id: str):
    """Keep provider metadata on the stream without leaking it to its consumer."""

    def source():
        with llm_call_metadata(purpose, fingerprint), llm_usage_attribution(
            session_id=session_id
        ):
            yield from stream

    iterator = iter(source())
    context = copy_context()
    try:
        while True:
            try:
                item = context.run(next, iterator)
            except StopIteration:
                return
            yield item
    finally:
        context.run(iterator.close)


def _consume_stream(
    stream: Iterator[StreamResponse],
    *,
    session_id: str,
    registry: ModelContextRegistry,
    cancellation_event: Event | None,
) -> Iterator[ChatCompletionStreamEvent]:
    answer_decoder = registry.stream_decoder()
    thinking_decoder = registry.stream_decoder()
    event_prefix = uuid4().hex[:8]
    answer_id = f"{event_prefix}-answer"
    thinking_id = f"{event_prefix}-thinking"
    thinking_open = False
    answer_completed = False
    answer_produced = False
    terminal_error = False
    turn_usage: TokenUsage | None = None
    pending_close: ChatCompletionStreamEvent | None = None

    def close_thinking() -> ChatCompletionStreamEvent | None:
        nonlocal thinking_open
        if not thinking_open:
            return None
        thinking_open = False
        return ChatCompletionStreamEvent(
            id=thinking_id,
            type="thought",
            session_id=session_id,
            done=True,
        )

    def flush_decoders() -> list[ChatCompletionStreamEvent]:
        events: list[ChatCompletionStreamEvent] = []
        thinking_tail = thinking_decoder.flush()
        if thinking_tail:
            events.append(
                ChatCompletionStreamEvent(
                    id=thinking_id,
                    type="thought",
                    session_id=session_id,
                    content=thinking_tail,
                )
            )
        answer_tail = answer_decoder.flush()
        if answer_tail:
            events.append(
                ChatCompletionStreamEvent(
                    id=answer_id,
                    type="final_answer",
                    session_id=session_id,
                    content=answer_tail,
                )
            )
        return events

    def error_event(message: str) -> ChatCompletionStreamEvent:
        return ChatCompletionStreamEvent(
            id=f"{uuid4().hex[:8]}-error",
            type="error",
            session_id=session_id,
            data={
                "error": message,
                "stage": "chat_completion_stream",
                "session_id": session_id,
            },
        )

    try:
        source = iter(stream)
        while cancellation_event is None or not cancellation_event.is_set():
            try:
                response = next(source)
            except StopIteration:
                break
            except Exception as exc:
                terminal_error = True
                if cancellation_event is None or not cancellation_event.is_set():
                    yield error_event(str(exc))
                break

            response_type = (
                response.response_type.value
                if isinstance(response.response_type, ResponseType)
                else response.response_type
            )
            if response_type == ResponseType.ANSWER.value and response.done and (
                response.finish_reason == FinishReasonIncomplete
            ):
                terminal_error = True
                yield error_event(STREAM_ENDED_EARLY_ERROR)
                # Go's stream forwarder treats an incomplete terminal frame as
                # a failed attempt. It never consumes later provider frames.
                break
            if response_type == ResponseType.ERROR.value:
                terminal_error = True
                yield error_event(response.content)
                break

            if response_type == ResponseType.THINKING.value:
                content = thinking_decoder.feed(response.content)
                if response.done:
                    content += thinking_decoder.flush()
                if content:
                    thinking_open = True
                    yield ChatCompletionStreamEvent(
                        id=thinking_id,
                        type="thought",
                        session_id=session_id,
                        content=content,
                    )
                if response.done:
                    closed = close_thinking()
                    if closed is not None:
                        yield closed
                continue

            if response_type != ResponseType.ANSWER.value:
                continue

            if response.usage is not None:
                turn_usage = response.usage
            if answer_completed:
                continue

            content = answer_decoder.feed(response.content)
            if response.done:
                content += answer_decoder.flush()
            if content.strip():
                answer_produced = True

            if not response.done:
                closed = close_thinking()
                if closed is not None:
                    yield closed
                yield ChatCompletionStreamEvent(
                    id=answer_id,
                    type="final_answer",
                    session_id=session_id,
                    content=content,
                )
                continue

            answer_completed = True
            truncated = is_length_finish_reason(response.finish_reason)
            if truncated and not answer_produced:
                content = EMPTY_TRUNCATED_ANSWER_FALLBACK
                answer_produced = True
            closed = close_thinking()
            if closed is not None:
                yield closed
            pending_close = ChatCompletionStreamEvent(
                id=answer_id,
                type="final_answer",
                session_id=session_id,
                content=content,
                done=True,
                truncated=truncated,
            )

        # A provider channel closing without an answer terminal frame is an
        # early EOF, even when it yielded reasoning or partial answer text.
        # Cancellation is different: the caller intentionally stopped the turn.
        if (
            not answer_completed
            and not terminal_error
            and (cancellation_event is None or not cancellation_event.is_set())
        ):
            yield error_event(STREAM_ENDED_EARLY_ERROR)

        for event in flush_decoders():
            yield event
        closed = close_thinking()
        if closed is not None:
            yield closed
        if pending_close is not None:
            yield ChatCompletionStreamEvent(
                id=pending_close.id,
                type=pending_close.type,
                session_id=pending_close.session_id,
                content=pending_close.content,
                done=True,
                truncated=pending_close.truncated,
                usage=turn_usage,
            )
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()


__all__ = [
    "EMPTY_TRUNCATED_ANSWER_FALLBACK",
    "STREAM_ENDED_EARLY_ERROR",
    "ChatCompletionStreamEvent",
    "StreamingChatClient",
    "StreamingChatModelService",
    "is_length_finish_reason",
    "start_knowledge_chat_stream",
]
