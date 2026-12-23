from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.conversation_history_runtime import (
    register_sql_conversation_history_runtime,
)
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
from rag_agentic.application.repository.conversation_history import (
    knowledge_bases,
    metadata as history_metadata,
    tenants as history_tenants,
)
from rag_agentic.application.repository.message import (
    ConversationMessage,
    metadata as message_metadata,
    sessions as message_sessions,
)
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


def test_sql_runtime_composes_vector_hits_with_owned_conversation_qa_pairs():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    message_metadata.create_all(engine)
    history_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(message_sessions).values(
                id="session-1",
                tenant_id=7,
                title="Design review",
                kind="",
                user_id="alice",
                deleted_at=None,
            )
        )
        session.execute(
            insert(knowledge_bases).values(
                id="history-kb", tenant_id=7, embedding_model_id="embedding-1", deleted_at=None
            )
        )
        session.execute(
            insert(history_tenants).values(
                id=7,
                chat_history_config={
                    "enabled": True,
                    "knowledge_base_id": "history-kb",
                    "embedding_model_id": "embedding-1",
                },
                retrieval_config={"embedding_top_k": 20},
            )
        )
    auth = KnowledgeSearchAuthorizationContext(SearchCaller(tenant_id=7, user_id="alice"))
    search = KnowledgeSearch([_hit("doc-1", 0.9)])
    runtime = register_sql_conversation_history_runtime(sessions, object())
    runtime.messages.create_message(
        ConversationMessage(
            "question-1", "session-1", "user", "We discussed some earlier topic", "request-1"
        )
    )
    runtime.messages.create_message(
        ConversationMessage(
            "answer-1", "session-1", "assistant", "The design uses Python", "request-1"
        )
    )
    runtime.messages.update_message_knowledge_id("answer-1", "doc-1")
    service = runtime.conversation_search_service(7, search, auth)

    assert runtime.config_provider.get_chat_history_config(7).is_configured
    assert search.hits[0].knowledge_id == "doc-1"
    assert [item.id for item in runtime.messages.get_messages_by_knowledge_ids(["doc-1"])] == [
        "answer-1"
    ]
    assert [
        item.id
        for item in runtime.vector_search(7, search, auth).search_messages(
            "How should that system be structured?", 5
        )
    ] == ["answer-1"]
    results = service.search_messages(
        "How should that system be structured?", tenant_id=7, owner_id="alice", limit=5
    )

    assert len(results) == 1
    assert results[0].session_title == "Design review"
    assert results[0].query_content == "We discussed some earlier topic"
    assert results[0].answer_content == "The design uses Python"
    assert results[0].match_type == "vector"
    assert search.calls[0][1] == "history-kb"
    engine.dispose()
