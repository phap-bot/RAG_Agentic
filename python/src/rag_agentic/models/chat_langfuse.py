"""Langfuse chat decorator ported from Tencent/WeKnora's Go wrapper.

The source contract is ``internal/models/chat/langfuse_wrapper.go``; see the
repository LICENSE for the original project's attribution and terms.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from typing import Iterator

from opentelemetry import context as otel_context

from rag_agentic.models.api import ChatResponse, Message, Options, TokenUsage
from rag_agentic.models.stream import ResponseType, StreamResponse
from rag_agentic.tracing.langfuse import (
    GenerationOptions,
    Manager,
    TokenUsage as LangfuseTokenUsage,
    get_manager,
)

_llm_call_metadata: ContextVar[tuple[str, str]] = ContextVar(
    "rag_agentic_llm_call_metadata", default=("", "")
)
_llm_usage_attribution: ContextVar[tuple[str, str, str]] = ContextVar(
    "rag_agentic_llm_usage_attribution", default=("", "", "")
)
_DISCOVER_MCP_TOOLS = "discover_mcp_tools"
_MCP_CATALOG_MAX_RUNES = 8000


@contextmanager
def llm_call_metadata(purpose: str = "", prefix_fingerprint: str = ""):
    """Attach the orchestration labels consumed by the Langfuse decorator."""
    token = _llm_call_metadata.set((purpose.strip(), prefix_fingerprint.strip()))
    try:
        yield
    finally:
        _llm_call_metadata.reset(token)


def current_llm_call_metadata() -> tuple[str, str]:
    """Return the labels for the current provider call, if orchestration set them."""
    return _llm_call_metadata.get()


@contextmanager
def llm_usage_attribution(
    session_id: str = "", principal_type: str = "", principal_id: str = ""
):
    """Attach a session and resolved caller identity to provider usage logs."""
    token = _llm_usage_attribution.set(
        (session_id.strip(), principal_type.strip(), principal_id.strip())
    )
    try:
        yield
    finally:
        _llm_usage_attribution.reset(token)


def current_llm_usage_attribution() -> tuple[str, str, str]:
    """Return session and principal attribution for the current provider call."""
    return _llm_usage_attribution.get()


def _describe_image(image: str) -> str:
    if not image.startswith("data:"):
        return image
    media_type = image[5:].split(";", 1)[0]
    size_kb = (len(image.encode("utf-8")) + 1023) // 1024
    return f"data:{media_type} ({size_kb} KB)"


def _tool_call_wire(call) -> dict:
    function = call.function
    value = {
        "id": call.id,
        "type": call.type,
        "function": {"name": function.name, "arguments": function.arguments},
    }
    if call.provider_metadata:
        value["provider_metadata"] = dict(call.provider_metadata)
    return value


def build_langfuse_messages(messages: list[Message]) -> list[dict]:
    """Serialize neutral messages and redact inline image bytes from traces."""
    result = []
    for message in messages:
        entry = {"role": message.role}
        if message.content:
            entry["content"] = message.content
        if message.multi_content:
            entry["content"] = [part.to_wire() for part in message.multi_content]
        if message.images:
            entry["images"] = [_describe_image(image) for image in message.images]
        if message.name:
            entry["name"] = message.name
        if message.tool_call_id:
            entry["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            entry["tool_calls"] = [call.to_wire() for call in message.tool_calls]
        if message.reasoning_content:
            entry["reasoning_content"] = message.reasoning_content
        result.append(entry)
    return result


def build_langfuse_model_parameters(options: Options | None) -> dict | None:
    if options is None:
        return None
    params = {}
    if options.temperature != 0:
        params["temperature"] = options.temperature
    if options.top_p != 0:
        params["top_p"] = options.top_p
    budget = options.completion_budget()
    if budget > 0:
        params["max_completion_tokens"] = budget
    if options.frequency_penalty != 0:
        params["frequency_penalty"] = options.frequency_penalty
    if options.presence_penalty != 0:
        params["presence_penalty"] = options.presence_penalty
    if options.seed != 0:
        params["seed"] = options.seed
    if options.tool_choice:
        params["tool_choice"] = options.tool_choice
    return params or None


def build_langfuse_chat_metadata(
    model_id: str,
    purpose: str,
    prefix_fingerprint: str,
    streaming: bool,
    options: Options | None,
) -> dict:
    tools = options.tools if options is not None else []
    metadata = {
        "model_id": model_id,
        "streaming": streaming,
        "has_tools": bool(tools),
        "call_purpose": purpose,
        "prompt_prefix_fingerprint": prefix_fingerprint,
    }
    if tools:
        names = []
        for tool in tools:
            name = tool.function.name
            names.append(name)
            description = tool.function.description
            if name == _DISCOVER_MCP_TOOLS and description:
                metadata["mcp_catalog"] = (
                    description
                    if len(description) <= _MCP_CATALOG_MAX_RUNES
                    else description[:_MCP_CATALOG_MAX_RUNES] + "…"
                )
        metadata["tool_names"] = names
    return metadata


def build_langfuse_generation_output(
    content: str,
    reasoning_content: str,
    finish_reason: str,
    tool_calls,
) -> dict:
    output = {
        "content": content,
        "tool_calls": [_tool_call_wire(call) for call in tool_calls]
        if tool_calls
        else None,
        "finish_reason": finish_reason,
    }
    if reasoning_content:
        output["reasoning_content"] = reasoning_content
    return output


def convert_usage(usage: TokenUsage | None) -> LangfuseTokenUsage | None:
    if usage is None or not any(
        (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens)
    ):
        return None
    return LangfuseTokenUsage(
        input=usage.prompt_tokens,
        output=usage.completion_tokens,
        total=usage.total_tokens,
        cache_read_input_tokens=usage.cache_read_tokens,
        cache_creation_input_tokens=usage.cache_write_tokens,
        cache_miss_input_tokens=usage.cache_miss_tokens,
        unit="TOKENS",
    )


class LangfuseChatClient:
    """Wrap a chat protocol client and observe completed generations."""

    def __init__(self, inner, manager: Manager | None = None):
        self._inner = inner
        self._manager = manager

    @property
    def inner(self):
        return self._inner

    @property
    def manager(self) -> Manager | None:
        return self._manager or get_manager()

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def output_limit(self, options: Options | None = None) -> int:
        resolve = getattr(self._inner, "output_limit", None)
        return (
            resolve(options)
            if callable(resolve)
            else (options.completion_budget() if options else 0)
        )

    def chat(self, messages, options=None, *, cancellation_event=None) -> ChatResponse:
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._call_chat(messages, options, cancellation_event)
        purpose, fingerprint = _llm_call_metadata.get()
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="chat.completion",
                model=self.get_model_name(),
                input=build_langfuse_messages(messages),
                metadata=build_langfuse_chat_metadata(
                    self.get_model_id(), purpose, fingerprint, False, options
                ),
                model_parameters=build_langfuse_model_parameters(options),
            ),
        )
        token = otel_context.attach(ctx)
        try:
            response = self._call_chat(messages, options, cancellation_event)
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            otel_context.detach(token)
        output = None
        usage = None
        if response is not None:
            output = build_langfuse_generation_output(
                response.content,
                response.reasoning_content,
                response.finish_reason,
                response.tool_calls,
            )
            usage = convert_usage(response.usage)
        generation.finish(output, usage)
        return response

    def _call_chat(self, messages, options, cancellation_event):
        if cancellation_event is None:
            return self._inner.chat(messages, options)
        return self._inner.chat(
            messages, options, cancellation_event=cancellation_event
        )

    def chat_stream(
        self, messages, options=None, *, cancellation_event=None
    ) -> Iterator[StreamResponse] | None:
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._call_chat_stream(messages, options, cancellation_event)
        purpose, fingerprint = _llm_call_metadata.get()
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="chat.completion.stream",
                model=self.get_model_name(),
                input=build_langfuse_messages(messages),
                metadata=build_langfuse_chat_metadata(
                    self.get_model_id(), purpose, fingerprint, True, options
                ),
                model_parameters=build_langfuse_model_parameters(options),
            ),
        )
        token = otel_context.attach(ctx)
        try:
            source = self._call_chat_stream(messages, options, cancellation_event)
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            # Provider startup is synchronous; iteration happens later in the
            # consumer context and does not need the generation span current.
            otel_context.detach(token)
        if source is None:
            generation.finish()
            return None
        return self._record_stream(source, generation, ctx)

    def _call_chat_stream(self, messages, options, cancellation_event):
        if cancellation_event is None:
            return self._inner.chat_stream(messages, options)
        return self._inner.chat_stream(
            messages, options, cancellation_event=cancellation_event
        )

    @staticmethod
    def _record_stream(source, generation, ctx):
        content: list[str] = []
        reasoning: list[str] = []
        usage: TokenUsage | None = None
        tool_calls = None
        finish_reason = ""
        first_token = False
        stream_error = None
        completed = False
        token = otel_context.attach(ctx)
        try:
            for response in source:
                if response.response_type == ResponseType.ERROR:
                    stream_error = RuntimeError(response.content)
                if response.response_type == ResponseType.THINKING and response.content:
                    if not first_token:
                        generation.mark_completion_start(datetime.now(timezone.utc))
                        first_token = True
                    reasoning.append(response.content)
                if response.response_type == ResponseType.ANSWER and response.content:
                    if not first_token:
                        generation.mark_completion_start(datetime.now(timezone.utc))
                        first_token = True
                    content.append(response.content)
                if response.usage is not None:
                    usage = response.usage
                if response.tool_calls:
                    tool_calls = deepcopy(response.tool_calls)
                if response.finish_reason:
                    finish_reason = response.finish_reason
                yield response
            completed = True
        except BaseException as error:
            if stream_error is None:
                stream_error = error
            raise
        finally:
            if not completed and stream_error is None:
                stream_error = RuntimeError("chat stream closed before completion")
            if completed or stream_error is not None:
                generation.finish(
                    build_langfuse_generation_output(
                        "".join(content), "".join(reasoning), finish_reason, tool_calls
                    ),
                    convert_usage(usage),
                    stream_error,
                )
            otel_context.detach(token)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap_chat_langfuse(client, manager: Manager | None = None):
    """Install the decorator only when Langfuse is active."""
    if client is None:
        return client
    active_manager = manager or get_manager()
    if active_manager is None or not active_manager.enabled:
        return client
    return LangfuseChatClient(client, active_manager)


__all__ = [
    "LangfuseChatClient",
    "build_langfuse_chat_metadata",
    "build_langfuse_generation_output",
    "build_langfuse_messages",
    "build_langfuse_model_parameters",
    "convert_usage",
    "llm_call_metadata",
    "wrap_chat_langfuse",
]
