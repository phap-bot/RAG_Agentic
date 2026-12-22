"""Connect the governed non-streaming LLM service to chat pipeline state."""

from __future__ import annotations

import logging
from typing import Any, Callable

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import CHAT_COMPLETION, ERR_MODEL_CALL, EventType, NextPlugin, PluginError
from rag_agentic.models.api import ChatResponse

logger = logging.getLogger(__name__)
CompleteTurn = Callable[[ChatManage], ChatResponse]


class ChatCompletionPlugin:
    """Execute one prepared knowledge-chat request and store its response."""

    def __init__(
        self,
        event_manager: Any | None,
        complete_turn: CompleteTurn,
    ) -> None:
        self._complete_turn = complete_turn
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHAT_COMPLETION]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        try:
            response = self._complete_turn(chat_manage)
            if response is None:
                raise RuntimeError("chat completion returned no response")
        except Exception as exc:
            logger.error(
                "chat completion failed session_id=%s model_id=%s",
                chat_manage.session_id,
                chat_manage.chat_model_id,
                exc_info=True,
            )
            return ERR_MODEL_CALL.with_error(exc)
        chat_manage.chat_response = response
        return next_plugin()


__all__ = ["ChatCompletionPlugin", "CompleteTurn"]
