"""Bridge the model stream consumer into the event-driven chat pipeline."""

from __future__ import annotations

from concurrent.futures import Executor, ThreadPoolExecutor
from collections.abc import Callable, Iterable
from dataclasses import replace
import logging
from typing import Any

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import (
    CHAT_COMPLETION_STREAM,
    ERR_MODEL_CALL,
    EventType,
    NextPlugin,
    PluginError,
)

logger = logging.getLogger(__name__)
StreamStarter = Callable[[ChatManage], Iterable[ChatCompletionStreamEvent]]
StreamEmitter = Callable[[Any, ChatCompletionStreamEvent], None]
TurnFinalizer = Callable[[ChatManage, ChatCompletionStreamEvent], None]


class ChatCompletionStreamPlugin:
    """Start Python's governed stream and deliver its events asynchronously."""

    def __init__(
        self,
        event_manager: Any | None,
        start_stream: StreamStarter,
        emit_event: StreamEmitter,
        *,
        executor: Executor | None = None,
        finalize_turn: TurnFinalizer | None = None,
    ) -> None:
        self._start_stream = start_stream
        self._emit_event = emit_event
        self._finalize_turn = finalize_turn
        self._executor = executor or ThreadPoolExecutor(
            max_workers=8, thread_name_prefix="chat-stream"
        )
        self._owns_executor = executor is None
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHAT_COMPLETION_STREAM]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if chat_manage.event_bus is None:
            return ERR_MODEL_CALL.with_error(RuntimeError("EventBus is required for streaming"))
        try:
            stream = self._start_stream(chat_manage)
            if stream is None:
                raise RuntimeError("chat stream returned nil iterator")
        except Exception as exc:
            return ERR_MODEL_CALL.with_error(exc)

        event_bus = chat_manage.event_bus
        session_id = chat_manage.session_id

        def consume() -> None:
            answer_parts: list[str] = []
            try:
                for event in stream:
                    if event.type == "final_answer":
                        answer_parts.append(event.content)
                    if (
                        self._finalize_turn is not None
                        and event.type == "final_answer"
                        and event.done
                    ):
                        try:
                            self._finalize_turn(
                                chat_manage,
                                replace(event, content="".join(answer_parts)),
                            )
                        except Exception:
                            logger.exception(
                                "chat assistant message persistence failed session_id=%s message_id=%s",
                                chat_manage.session_id,
                                chat_manage.message_id,
                            )
                            self._emit_event(
                                event_bus,
                                ChatCompletionStreamEvent(
                                    id="chat-stream-persistence-error",
                                    type="error",
                                    session_id=session_id,
                                    content="Failed to save assistant message",
                                    done=True,
                                ),
                            )
                            return
                    self._emit_event(event_bus, event)
            except Exception:
                logger.warning("chat completion stream consumer failed session_id=%s", session_id, exc_info=True)
                try:
                    self._emit_event(
                        event_bus,
                        ChatCompletionStreamEvent(
                            id="chat-stream-error",
                            type="error",
                            session_id=session_id,
                            content="Chat response stream failed",
                            done=True,
                        ),
                    )
                except Exception:
                    logger.warning("chat stream error event emission failed", exc_info=True)

        self._executor.submit(consume)
        return next_plugin()

    def close(self, wait: bool = True) -> None:
        """Shut down only the worker pool owned by this plugin."""
        if self._owns_executor:
            self._executor.shutdown(wait=wait)


__all__ = ["ChatCompletionStreamPlugin", "StreamEmitter", "StreamStarter", "TurnFinalizer"]
