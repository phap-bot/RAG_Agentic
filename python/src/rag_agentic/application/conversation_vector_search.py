"""Vector retrieval for indexed conversation history."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

from rag_agentic.application.knowledge_search import RetrievalConfig, RerankOptions, SearchParams
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService
from rag_agentic.application.repository.message import MessageRepository
from rag_agentic.models.conversation_search import ConversationSearchMessage


@dataclass(frozen=True, slots=True)
class ConversationHistoryConfig:
    """Tenant-owned settings for the managed conversation history index."""

    enabled: bool = False
    knowledge_base_id: str = ""
    embedding_model_id: str = ""

    @property
    def is_configured(self) -> bool:
        return self.enabled and bool(self.knowledge_base_id) and bool(self.embedding_model_id)


class ConversationHistoryConfigProvider(Protocol):
    def get_chat_history_config(self, tenant_id: int) -> ConversationHistoryConfig: ...

    def get_retrieval_config(self, tenant_id: int) -> RetrievalConfig: ...


class ConversationHistoryVectorSearch:
    """Use the tenant's managed KB for vector-only conversation retrieval.

    Keyword retrieval remains on the messages table. Results are resolved back
    to live message rows by their KB document ID and later owner-checked by the
    conversation search application service.
    """

    def __init__(
        self,
        tenant_id: int,
        knowledge_search: KnowledgeSearchService,
        message_repository: MessageRepository,
        config_provider: ConversationHistoryConfigProvider,
        authorization_context: KnowledgeSearchAuthorizationContext,
    ) -> None:
        if tenant_id <= 0:
            raise ValueError("conversation history search requires a tenant")
        self._tenant_id = tenant_id
        self._knowledge_search = knowledge_search
        self._message_repository = message_repository
        self._config_provider = config_provider
        self._authorization_context = authorization_context

    def search_messages(self, query: str, limit: int) -> tuple[ConversationSearchMessage, ...]:
        config = self._config_provider.get_chat_history_config(self._tenant_id)
        if not config.is_configured or not query.strip() or limit <= 0:
            return ()

        retrieval = self._config_provider.get_retrieval_config(self._tenant_id)
        params = SearchParams(
            query_text=query.strip(),
            match_count=retrieval.effective_embedding_top_k(),
            vector_threshold=retrieval.effective_vector_threshold(),
            disable_keywords_match=True,
            rerank=(
                RerankOptions(
                    enabled=True,
                    model_id=retrieval.rerank_model_id,
                    top_k=retrieval.effective_rerank_top_k(),
                )
                if retrieval.rerank_model_id
                else None
            ),
        )
        results = self._knowledge_search.search(
            self._tenant_id,
            config.knowledge_base_id,
            params,
            retrieval_config=retrieval,
            authorization_context=self._authorization_context,
        ).results

        scores: dict[str, float] = {}
        for result in results:
            if result.knowledge_id:
                scores[result.knowledge_id] = max(
                    result.score, scores.get(result.knowledge_id, float("-inf"))
                )
        if not scores:
            return ()

        messages = self._message_repository.get_messages_by_knowledge_ids(tuple(scores))
        ranked = [
            replace(message, score=scores[message.knowledge_id], match_type="vector")
            for message in messages
            if message.knowledge_id in scores
        ]
        ranked.sort(key=lambda message: (-message.score, message.created_at, message.id))
        return tuple(ranked[:limit])


__all__ = ["ConversationHistoryConfig", "ConversationHistoryConfigProvider", "ConversationHistoryVectorSearch"]
