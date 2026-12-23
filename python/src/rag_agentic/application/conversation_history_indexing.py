"""Create Chat History KB records for completed conversation turns."""

from __future__ import annotations

from typing import Protocol
import logging
import re
from uuid import uuid4

from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.application.conversation_vector_search import (
    ConversationHistoryConfigProvider,
)
from rag_agentic.application.repository.message import MessageRepository
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.transport.document_process_task import document_process_task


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


class ConversationHistoryKnowledgeStore(Protocol):
    def create_pending_passage(
        self, tenant_id: int, knowledge_base_id: str, embedding_model_id: str, knowledge_id: str
    ) -> None: ...

    def mark_enqueue_failed(self, knowledge_id: str) -> None: ...


class DocumentProcessTaskEnqueuer(Protocol):
    def enqueue(self, task: object) -> object: ...


class QueuedConversationPassageWriter:
    """Persist a passage knowledge row and enqueue the shared ingest worker."""

    def __init__(
        self,
        knowledge_store: ConversationHistoryKnowledgeStore,
        task_enqueuer: DocumentProcessTaskEnqueuer,
    ) -> None:
        self._knowledge_store = knowledge_store
        self._task_enqueuer = task_enqueuer

    def create_passage_knowledge(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        embedding_model_id: str,
        passage: str,
    ) -> str:
        safe_passage = _validate_passage(passage)
        if tenant_id <= 0 or not knowledge_base_id or not embedding_model_id:
            raise ValueError("passage indexing requires tenant, knowledge base, and embedding model")
        knowledge_id = str(uuid4())
        self._knowledge_store.create_pending_passage(
            tenant_id, knowledge_base_id, embedding_model_id, knowledge_id
        )
        payload = DocumentProcessPayload(
            tenant_id=tenant_id,
            knowledge_id=knowledge_id,
            knowledge_base_id=knowledge_base_id,
            passages=(safe_passage,),
        )
        try:
            self._task_enqueuer.enqueue(document_process_task(payload.to_json()))
        except Exception:
            try:
                self._knowledge_store.mark_enqueue_failed(knowledge_id)
            except Exception:
                logger.exception("failed to mark conversation history knowledge enqueue failure id=%s", knowledge_id)
            # Go returns the created knowledge row even when Asynq enqueue fails.
            logger.warning("failed to enqueue conversation history knowledge id=%s", knowledge_id, exc_info=True)
        return knowledge_id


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


_UNSAFE_PASSAGE = re.compile(
    r"(?is)<script[^>]*>.*?</script>|<iframe[^>]*>.*?</iframe>|"
    r"<object[^>]*>.*?</object>|<embed[^>]*>.*?</embed>|<embed[^>]*>|"
    r"<form[^>]*>.*?</form>|<input[^>]*>|<button[^>]*>.*?</button>|"
    r"javascript:|vbscript:|onload\s*=|onerror\s*=|onclick\s*=|"
    r"onmouseover\s*=|onfocus\s*=|onblur\s*="
)


def _validate_passage(passage: str) -> str:
    if not isinstance(passage, str):
        raise TypeError("passage must be a string")
    if any((ord(char) < 32 and char not in "\t\n\r") or 0xD800 <= ord(char) <= 0xDFFF for char in passage):
        raise ValueError("passage contains invalid control characters")
    if _UNSAFE_PASSAGE.search(passage):
        raise ValueError("passage contains unsafe markup")
    return passage.strip()


__all__ = [
    "ConversationHistoryIndexer",
    "ConversationHistoryKnowledgeStore",
    "ConversationPassageWriter",
    "DocumentProcessTaskEnqueuer",
    "QueuedConversationPassageWriter",
]
