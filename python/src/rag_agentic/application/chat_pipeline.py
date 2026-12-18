"""Event-driven chat stage dispatch.

Ports the plugin chain in ``internal/application/service/chat_pipeline/chat_pipeline.go``.
The Go pipeline's feature plugins are migrated as separate units and register
with this manager when their Python equivalents are added.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


EventType = str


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


__all__ = [
    "ERR_GET_CHAT_MODEL",
    "ERR_GET_HISTORY",
    "ERR_MODEL_CALL",
    "ERR_RERANK",
    "ERR_SEARCH",
    "ERR_SEARCH_NOTHING",
    "ERR_TEMPLATE_EXECUTE",
    "ERR_TEMPLATE_PARSE",
    "ChatPipelinePlugin",
    "EventManager",
    "EventType",
    "PluginError",
]
