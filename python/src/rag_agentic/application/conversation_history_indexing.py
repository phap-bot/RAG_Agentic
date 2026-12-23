"""Create Chat History KB records for completed conversation turns."""

from __future__ import annotations

from typing import Protocol
import logging

from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.application.conversation_vector_search import (
    ConversationHistoryConfigProvider,
)
from rag_agentic.application.repository.message import MessageRepository


logger = logging.getLogger(__name__)


class ConversationPassageWriter(Protocol):
    """Create a passage knowledge record and schedule its normal ingest task."""

    def create_passage_knowledge(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        embedding_model_id: str,
        passage: str,
    ) -> str: ...


class ConversationHistoryIndexer:
    """Index a persisted Q&A turn and link its assistant message to the KB row."""

    def __init__(
        self,
        messages: MessageRepository,
        config_provider: ConversationHistoryConfigProvider,
        passage_writer: ConversationPassageWriter,
    ) -> None:
        self._messages = messages
        self._config_provider = config_provider
        self._passage_writer = passage_writer

    def index_completed_turn(
        self,
        tenant_id: int,
        user_query: str,
        assistant_answer: str,
        message_id: str,
        session_id: str,
    ) -> bool:
        """Best-effort index operation matching Go's ``IndexMessageToKB``."""
        answer = strip_think_blocks(assistant_answer)
        if not user_query.strip() and not answer:
            return False
        if tenant_id <= 0 or not message_id or not session_id:
            return False

        config = self._config_provider.get_chat_history_config(tenant_id)
        if not config.is_configured:
            return False

        passage = f"[Session: {session_id}]\nQ: {user_query}\nA: {answer}"
        try:
            knowledge_id = self._passage_writer.create_passage_knowledge(
                tenant_id,
                config.knowledge_base_id,
                config.embedding_model_id,
                passage,
            )
            if not knowledge_id:
                raise RuntimeError("passage writer returned an empty knowledge ID")
            if not self._messages.update_message_knowledge_id(message_id, knowledge_id):
                logger.warning(
                    "chat history knowledge created but message link was not saved message_id=%s",
                    message_id,
                )
                return False
            return True
        except Exception:
            logger.warning(
                "failed to index completed conversation message_id=%s",
                message_id,
                exc_info=True,
            )
            return False


__all__ = ["ConversationHistoryIndexer", "ConversationPassageWriter"]
