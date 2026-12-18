"""Event-driven chat stage dispatch.

Ports the plugin chain in ``internal/application/service/chat_pipeline/chat_pipeline.go``.
The Go pipeline's feature plugins are migrated as separate units and register
with this manager when their Python equivalents are added.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
from threading import Event
from typing import Any, Callable, Iterable, Protocol


EventType = str

LOAD_HISTORY = "load_history"
MEMORY_RECALL = "memory_recall"
QUERY_UNDERSTAND = "query_understand"
CHUNK_SEARCH = "chunk_search"
CHUNK_SEARCH_PARALLEL = "chunk_search_parallel"
ENTITY_SEARCH = "entity_search"
CHUNK_RERANK = "chunk_rerank"
WEB_FETCH = "web_fetch"
CHUNK_MERGE = "chunk_merge"
DATA_ANALYSIS = "data_analysis"
INTO_CHAT_MESSAGE = "into_chat_message"
CHAT_COMPLETION = "chat_completion"
CHAT_COMPLETION_STREAM = "chat_completion_stream"
FILTER_TOP_K = "filter_top_k"


@dataclass(slots=True)
class PluginError:
    """A pipeline error with a stable public description and error type."""

    description: str = ""
    error_type: str = ""
    err: BaseException | None = None

    def with_error(self, err: BaseException) -> PluginError:
        """Return a fresh error value, preserving the Go template semantics."""
        return PluginError(self.description, self.error_type, err)


NextPlugin = Callable[[], PluginError | None]


ERR_SEARCH_NOTHING = PluginError("No relevant content found", "search_nothing")
ERR_SEARCH = PluginError("Failed to search knowledge base", "search_failed")
ERR_RERANK = PluginError("Reranking failed", "rerank_failed")
ERR_GET_CHAT_MODEL = PluginError("Failed to get chat model", "get_chat_model_failed")
ERR_TEMPLATE_PARSE = PluginError("Failed to parse context template", "template_parse_failed")
ERR_TEMPLATE_EXECUTE = PluginError(
    "Failed to generate search content", "template_execution_failed"
)
ERR_MODEL_CALL = PluginError("Failed to call model", "model_call_failed")
ERR_GET_HISTORY = PluginError("Failed to get conversation history", "get_history_failed")


PIPELINES: dict[str, tuple[EventType, ...]] = {
    "chat": (CHAT_COMPLETION,),
    "chat_stream": (CHAT_COMPLETION_STREAM,),
    "chat_history_stream": (LOAD_HISTORY, CHAT_COMPLETION_STREAM),
    "rag": (
        CHUNK_SEARCH,
        CHUNK_RERANK,
        CHUNK_MERGE,
        INTO_CHAT_MESSAGE,
        CHAT_COMPLETION,
    ),
    "rag_stream": (
        LOAD_HISTORY,
        QUERY_UNDERSTAND,
        CHUNK_SEARCH_PARALLEL,
        CHUNK_RERANK,
        CHUNK_MERGE,
        FILTER_TOP_K,
        DATA_ANALYSIS,
        INTO_CHAT_MESSAGE,
        CHAT_COMPLETION_STREAM,
    ),
}


class PipelineBuilder:
    """Build an ordered event sequence with conditional stage inclusion."""

    def __init__(self) -> None:
        self._stages: list[EventType] = []

    def add(self, *stages: EventType) -> PipelineBuilder:
        self._stages.extend(stages)
        return self

    def add_if(self, condition: bool, *stages: EventType) -> PipelineBuilder:
        if condition:
            self._stages.extend(stages)
        return self

    def build(self) -> list[EventType]:
        """Return an independent list; later builder edits cannot mutate it."""
        return list(self._stages)


class ChatPipelinePlugin(Protocol):
    """One stage that handles selected events and may continue the chain."""

    def activation_events(self) -> list[EventType]: ...

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: Any,
        next_plugin: NextPlugin,
    ) -> PluginError | None: ...


Handler = Callable[[Any, EventType, Any], PluginError | None]


class EventManager:
    """Register ordered plugin listeners and dispatch their middleware chain."""

    def __init__(self) -> None:
        self._listeners: dict[EventType, list[ChatPipelinePlugin]] = {}
        self._handlers: dict[EventType, Handler] = {}

    def register(self, plugin: ChatPipelinePlugin) -> None:
        for event_type in plugin.activation_events():
            listeners = self._listeners.setdefault(event_type, [])
            listeners.append(plugin)
            self._handlers[event_type] = self._build_handler(listeners)

    @staticmethod
    def _build_handler(plugins: list[ChatPipelinePlugin]) -> Handler:
        def terminal(_context: Any, _event_type: EventType, _chat_manage: Any):
            return None

        next_handler: Handler = terminal
        for plugin in reversed(plugins):
            previous = next_handler

            def invoke(
                context: Any,
                event_type: EventType,
                chat_manage: Any,
                *,
                current: ChatPipelinePlugin = plugin,
                following: Handler = previous,
            ) -> PluginError | None:
                return current.on_event(
                    context,
                    event_type,
                    chat_manage,
                    lambda: following(context, event_type, chat_manage),
                )

            next_handler = invoke
        return next_handler

    def trigger(
        self, context: Any, event_type: EventType, chat_manage: Any
    ) -> PluginError | None:
        handler = self._handlers.get(event_type)
        if handler is None:
            return None
        return handler(context, event_type, chat_manage)

    def trigger_pipeline(
        self,
        context: Any,
        event_types: Iterable[EventType],
        chat_manage: Any,
        *,
        cancellation_event: Event | None = None,
        before_stage: Callable[[Any, EventType, Any], None] | None = None,
        on_search_nothing: Callable[[Any, Any], None] | None = None,
    ) -> PluginError | None:
        """Run stages in order, stopping on cancellation or the first error.

        The Go KnowledgeQA runner treats the shared ``ERR_SEARCH_NOTHING``
        sentinel as a successful short circuit after invoking its fallback
        handler. Requiring the fallback callback here keeps that result from
        silently dropping a chat turn when a caller has no fallback policy.
        """
        for event_type in event_types:
            if cancellation_event is not None and cancellation_event.is_set():
                raise CancelledError("chat pipeline cancelled")
            if before_stage is not None:
                before_stage(context, event_type, chat_manage)
                if cancellation_event is not None and cancellation_event.is_set():
                    raise CancelledError("chat pipeline cancelled")
            error = self.trigger(context, event_type, chat_manage)
            # Cancellation takes precedence over ERR_SEARCH_NOTHING, matching
            # KnowledgeQAByEvent's ctx.Err() check before fallback handling.
            if cancellation_event is not None and cancellation_event.is_set():
                raise CancelledError("chat pipeline cancelled")
            if error is ERR_SEARCH_NOTHING:
                if on_search_nothing is None:
                    return error
                on_search_nothing(context, chat_manage)
                return None
            if error is not None:
                return error
        return None


__all__ = [
    "CHAT_COMPLETION",
    "CHAT_COMPLETION_STREAM",
    "CHUNK_MERGE",
    "CHUNK_RERANK",
    "CHUNK_SEARCH",
    "CHUNK_SEARCH_PARALLEL",
    "DATA_ANALYSIS",
    "ENTITY_SEARCH",
    "ERR_GET_CHAT_MODEL",
    "ERR_GET_HISTORY",
    "ERR_MODEL_CALL",
    "ERR_RERANK",
    "ERR_SEARCH",
    "ERR_SEARCH_NOTHING",
    "ERR_TEMPLATE_EXECUTE",
    "ERR_TEMPLATE_PARSE",
    "FILTER_TOP_K",
    "INTO_CHAT_MESSAGE",
    "LOAD_HISTORY",
    "MEMORY_RECALL",
    "PIPELINES",
    "QUERY_UNDERSTAND",
    "WEB_FETCH",
    "ChatPipelinePlugin",
    "EventManager",
    "EventType",
    "PipelineBuilder",
    "PluginError",
]
