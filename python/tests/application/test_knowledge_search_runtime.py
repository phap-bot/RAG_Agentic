from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_search import RerankOptions, SearchParams
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_runtime import (
    AuthorizedSQLKnowledgeSearchBackend,
    SQLKnowledgeSearchResultProcessor,
)
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService, SearchHit
from rag_agentic.application.repository.knowledge_search import (
    metadata as search_metadata,
    search_chunks,
    search_knowledges,
)
from rag_agentic.application.repository.knowledge_search_access import (
    kb_shares,
    metadata as share_metadata,
    organization_tenant_members,
    organizations,
)
from rag_agentic.models.rerank_passage import PassageSource


class RetrievalBackendStub:
    def __init__(self):
        self.candidate_calls = []
        self.image_calls = []

    def hybrid_search_candidates(
        self,
        tenant_id,
        knowledge_base_id,
        params,
        *,
        authorization_context=None,
        cancellation_event=None,
    ):
        self.candidate_calls.append((tenant_id, knowledge_base_id, params))
        self.candidate_authorization_context = authorization_context
        self.candidate_cancellation_event = cancellation_event
        return [SearchIndexHit("chunk", "doc", knowledge_base_id, 0.8)]

    def read_chunk_image(self, tenant_id, result, cancellation_event):
        self.image_calls.append((tenant_id, result.id, cancellation_event))
        return b"image-bytes"


def make_runtime():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    search_metadata.create_all(engine)
    share_metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.execute(
            insert(search_knowledges),
            [
                {
                    "id": "doc",
                    "tenant_id": 8,
                    "knowledge_base_id": "shared-kb",
                    "parse_status": "completed",
                    "title": "Shared document",
                    "description": "",
                    "source": "",
                    "channel": "api",
                    "file_name": "shared.txt",
                    "metadata": {"scope": "authorized"},
                    "custom_metadata": {},
                    "deleted_at": None,
                }
            ],
        )
        session.execute(
            insert(search_chunks),
            [
                {
                    "id": "chunk",
                    "tenant_id": 8,
                    "knowledge_id": "doc",
                    "knowledge_base_id": "shared-kb",
                    "content": "authorized search body",
                    "content_revision": 1,
                    "chunk_index": 2,
                    "is_enabled": True,
                    "index_status": "ready",
                    "start_at": 10,
                    "end_at": 34,
                    "pre_chunk_id": "",
                    "next_chunk_id": "",
                    "chunk_type": "text",
                    "parent_chunk_id": "",
                    "relation_chunks": None,
                    "metadata": None,
                    "image_info": "",
                    "context_header": "",
                    "source_locators": None,
                    "deleted_at": None,
                }
            ],
        )
        session.execute(insert(organizations), [{"id": "org", "deleted_at": None}])
        session.execute(
            insert(organization_tenant_members),
            [
                {"id": "source", "organization_id": "org", "tenant_id": 8, "role": "admin"},
                {"id": "caller", "organization_id": "org", "tenant_id": 7, "role": "viewer"},
            ],
        )
        session.execute(
            insert(kb_shares),
            [
                {
                    "id": "share",
                    "knowledge_base_id": "shared-kb",
                    "organization_id": "org",
                    "source_tenant_id": 8,
                    "permission": "admin",
                    "deleted_at": None,
                }
            ],
        )
    retrieval = RetrievalBackendStub()
    backend = AuthorizedSQLKnowledgeSearchBackend(
        retrieval, SQLKnowledgeSearchResultProcessor(sessions)
    )
    return engine, backend, retrieval


def test_search_service_threads_auth_context_through_sql_hydration():
    engine, backend, retrieval = make_runtime()
    try:
        service = KnowledgeSearchService(backend, object())

        denied = service.search(
            7,
            "shared-kb",
            SearchParams(query_text="query", match_count=1, rerank=RerankOptions(enabled=False)),
        )
        allowed = service.search(
            7,
            "shared-kb",
            SearchParams(query_text="query", match_count=1, rerank=RerankOptions(enabled=False)),
            authorization_context=KnowledgeSearchAuthorizationContext(
                SearchCaller(7, "user-7", "viewer")
            ),
        )

        assert denied.results == ()
        assert [item.id for item in allowed.results] == ["chunk"]
        assert allowed.results[0].passage.content == "authorized search body"
        assert allowed.results[0].knowledge_base_id == "shared-kb"
        assert len(retrieval.candidate_calls) == 2
        assert retrieval.candidate_authorization_context == KnowledgeSearchAuthorizationContext(
            SearchCaller(7, "user-7", "viewer")
        )
    finally:
        engine.dispose()


def test_composed_backend_delegates_image_reads_while_authenticating_hydration():
    engine, backend, retrieval = make_runtime()
    try:
        result = SearchHit("chunk", passage=PassageSource("body"), score=0.8)
        assert backend.read_chunk_image(7, result, None) == b"image-bytes"
        assert retrieval.image_calls == [(7, "chunk", None)]
    finally:
        engine.dispose()
