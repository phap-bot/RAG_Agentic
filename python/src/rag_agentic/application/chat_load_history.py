"""Load prior complete turns once before memory and query understanding."""

from __future__ import annotations

import logging
from typing import Any

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import EventType, LOAD_HISTORY, NextPlugin, PluginError
from rag_agentic.application.query_understanding import (
    ConversationHistoryReader,
    load_and_process_conversation_history,
)

logger = logging.getLogger(__name__)


class ChatLoadHistoryPlugin:
    """Populate ``ChatManage.history`` with the latest complete conversation turns."""

    def __init__(self, event_manager: Any | None, message_service: ConversationHistoryReader) -> None:
        self._message_service = message_service
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [LOAD_HISTORY]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if chat_manage.max_rounds <= 0 or chat_manage.history_loaded:
            return next_plugin()
        try:
            chat_manage.history = load_and_process_conversation_history(
                self._message_service,
                chat_manage.session_id,
                chat_manage.max_rounds,
                chat_manage.max_rounds * 2 + 10,
                locale=chat_manage.locale or "en-US",
            )
            chat_manage.history_loaded = True
        except Exception:
            logger.warning(
                "chat history fetch failed session_id=%s", chat_manage.session_id,
                exc_info=True,
            )
        return next_plugin()


__all__ = ["ChatLoadHistoryPlugin"]
