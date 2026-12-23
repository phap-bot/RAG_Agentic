from datetime import datetime, timezone

from rag_agentic.application.conversation_vector_search import (
    ConversationHistoryConfig,
    ConversationHistoryVectorSearch,
    RepositoryConversationHistoryConfigProvider,
)
from rag_agentic.application.knowledge_search import RetrievalConfig
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_service import KnowledgeSearchResult, SearchHit
from rag_agentic.models.conversation_search import ConversationSearchMessage
from rag_agentic.models.rerank_passage import PassageSource


class ConfigProvider:
    def __init__(self, config, retrieval=None):
        self.config = config
        self.retrieval = retrieval or RetrievalConfig()
        self.calls = []

    def get_chat_history_config(self, tenant_id):
        self.calls.append(("chat_history", tenant_id))
        return self.config

    def get_retrieval_config(self, tenant_id):
        self.calls.append(("retrieval", tenant_id))
        return self.retrieval


def test_repository_config_provider_decodes_tenant_chat_history_and_retrieval_settings():
    class Settings:
        def get_conversation_history_settings(self, tenant_id):
            assert tenant_id == 7
            return (
                {
                    "enabled": True,
                    "knowledge_base_id": "history-kb",
                    "embedding_model_id": "embedding-1",
                },
                {"embedding_top_k": 40, "vector_threshold": 0.33, "rerank_model_id": "reranker"},
            )

    provider = RepositoryConversationHistoryConfigProvider(Settings())

    assert provider.get_chat_history_config(7).is_configured
    retrieval = provider.get_retrieval_config(7)
    assert retrieval.embedding_top_k == 40
    assert retrieval.vector_threshold == 0.33
    assert retrieval.rerank_model_id == "reranker"


class KnowledgeSearch:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, tenant_id, knowledge_base_id, params, **kwargs):
        self.calls.append((tenant_id, knowledge_base_id, params, kwargs))
        return KnowledgeSearchResult(self.hits)


class MessageRepository:
    def __init__(self, messages):
        self.messages = messages
        self.knowledge_ids = ()

    def get_messages_by_knowledge_ids(self, knowledge_ids):
        self.knowledge_ids = knowledge_ids
        return [item for item in self.messages if item.knowledge_id in knowledge_ids]


def _hit(knowledge_id, score):
    return SearchHit(
        id=f"chunk-{knowledge_id}",
        passage=PassageSource("Conversation content"),
        score=score,
        knowledge_id=knowledge_id,
    )


def _message(message_id, knowledge_id, at):
    return ConversationSearchMessage(
        id=message_id,
        session_id="session-1",
        session_title="Chat",
        request_id=message_id,
        role="assistant",
        content="Answer",
        created_at=datetime(2025, 1, at, tzinfo=timezone.utc),
        knowledge_id=knowledge_id,
    )


def test_conversation_vector_search_uses_vector_only_kb_and_maps_scores_to_messages():
    retrieval = RetrievalConfig(
        embedding_top_k=25,
        vector_threshold=0.42,
        rerank_model_id="reranker-1",
        rerank_top_k=6,
    )
    provider = ConfigProvider(
        ConversationHistoryConfig(True, "history-kb", "embedding-1"), retrieval
    )
    knowledge_search = KnowledgeSearch([_hit("doc-old", 0.72), _hit("doc-new", 0.91)])
    messages = MessageRepository(
        [_message("old", "doc-old", 1), _message("new", "doc-new", 2)]
    )
    auth = KnowledgeSearchAuthorizationContext(SearchCaller(tenant_id=7, user_id="alice"))
    service = ConversationHistoryVectorSearch(7, knowledge_search, messages, provider, auth)

    result = service.search_messages("  prior decision  ", 1)

    assert [item.id for item in result] == ["new"]
    assert result[0].score == 0.91 and result[0].match_type == "vector"
    assert messages.knowledge_ids == ("doc-old", "doc-new")
    tenant_id, kb_id, params, kwargs = knowledge_search.calls[0]
    assert (tenant_id, kb_id) == (7, "history-kb")
    assert params.query_text == "prior decision"
    assert params.match_count == 25
    assert params.vector_threshold == 0.42
    assert params.disable_keywords_match
    assert params.rerank.model_id == "reranker-1"
    assert kwargs["authorization_context"] is auth


def test_conversation_vector_search_skips_disabled_or_incomplete_configuration():
    provider = ConfigProvider(ConversationHistoryConfig(enabled=True))
    knowledge_search = KnowledgeSearch([_hit("doc-1", 0.8)])
    messages = MessageRepository([_message("message-1", "doc-1", 1)])
    auth = KnowledgeSearchAuthorizationContext(SearchCaller(tenant_id=7, user_id="alice"))
    service = ConversationHistoryVectorSearch(7, knowledge_search, messages, provider, auth)

    assert service.search_messages("query", 5) == ()
    assert not knowledge_search.calls
    assert not messages.knowledge_ids
