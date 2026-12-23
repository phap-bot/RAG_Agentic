"""Composition for SQL-backed conversation history indexing and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.conversation_history_indexing import (
    ConversationHistoryIndexer,
    DocumentProcessTaskEnqueuer,
    QueuedConversationPassageWriter,
)
from rag_agentic.application.conversation_search import ConversationSearchApplicationService
from rag_agentic.application.conversation_vector_search import (
    ConversationHistoryVectorSearch,
    RepositoryConversationHistoryConfigProvider,
)
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService
from rag_agentic.application.repository.conversation_history import (
    SQLConversationHistoryKnowledgeStore,
    SQLConversationHistorySettingsRepository,
)
from rag_agentic.application.repository.message import MessageRepository


@dataclass(frozen=True, slots=True)
class ConversationHistoryRuntime:
    """Shared components for finalization, agent tools, and vector search."""

    messages: MessageRepository
    config_provider: RepositoryConversationHistoryConfigProvider
    indexer: ConversationHistoryIndexer

    def vector_search(
        self,
        tenant_id: int,
        knowledge_search: KnowledgeSearchService,
        authorization_context: KnowledgeSearchAuthorizationContext,
    ) -> ConversationHistoryVectorSearch:
        return ConversationHistoryVectorSearch(
            tenant_id,
            knowledge_search,
            self.messages,
            self.config_provider,
            authorization_context,
        )

    def conversation_search_service(
        self,
        tenant_id: int,
        knowledge_search: KnowledgeSearchService,
        authorization_context: KnowledgeSearchAuthorizationContext,
    ) -> ConversationSearchApplicationService:
        """Compose keyword search, owner checks, and configured KB vector search."""
        return ConversationSearchApplicationService(
            self.messages,
            self.vector_search(tenant_id, knowledge_search, authorization_context),
        )


def register_sql_conversation_history_runtime(
    sessions: sessionmaker[Session], task_enqueuer: DocumentProcessTaskEnqueuer
) -> ConversationHistoryRuntime:
    """Build the tenant-backed history services over the shared SQL schema."""
    messages = MessageRepository(sessions)
    settings = SQLConversationHistorySettingsRepository(sessions)
    config_provider = RepositoryConversationHistoryConfigProvider(settings)
    knowledge_store = SQLConversationHistoryKnowledgeStore(sessions)
    passage_writer = QueuedConversationPassageWriter(knowledge_store, task_enqueuer)
    indexer = ConversationHistoryIndexer(messages, config_provider, passage_writer)
    return ConversationHistoryRuntime(messages, config_provider, indexer)


__all__ = ["ConversationHistoryRuntime", "register_sql_conversation_history_runtime"]
