from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_search_hydration import (
    ImageInfoEnrichment,
    KnowledgeSearchHydrator,
)
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchReadPolicy,
    SearchCaller,
    SearchReadGrant,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_plan import KnowledgeBaseSearchInfo
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.repository.knowledge_search import (
    SQLKnowledgeBaseSearchCatalog,
    SQLKnowledgeSearchHydrationStorage,
    metadata,
    knowledge_bases,
    search_chunks,
    search_knowledges,
)
from rag_agentic.models.rerank_passage import PassageSource


class ReadAuthorizer:
    def __init__(self, allowed):
        self.allowed = allowed
        self.calls = []

    def can_read(self, knowledge_base_id, owner_tenant_id):
        self.calls.append((knowledge_base_id, owner_tenant_id))
        return self.allowed.get(knowledge_base_id, False)


def make_store():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    return engine, sessions


def knowledge_row(identifier, tenant_id, kb_id, **extra):
    values = {
        "id": identifier,
        "tenant_id": tenant_id,
        "knowledge_base_id": kb_id,
        "parse_status": "completed",
        "title": identifier,
        "description": "",
        "source": "",
        "channel": "api",
        "file_name": identifier + ".txt",
        "metadata": {"origin": "test"},
        "custom_metadata": {},
        "deleted_at": None,
    }
    return values | extra


def chunk_row(identifier, tenant_id, kb_id, knowledge_id, **extra):
    values = {
        "id": identifier,
        "tenant_id": tenant_id,
        "knowledge_base_id": kb_id,
        "knowledge_id": knowledge_id,
        "content": identifier,
        "content_revision": 0,
        "chunk_index": 0,
        "is_enabled": True,
        "index_status": "ready",
        "start_at": 0,
        "end_at": 0,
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
    return values | extra


def test_batch_reads_filter_deleted_and_unauthorized_rows_across_shared_tenants():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges),
                [
                    knowledge_row("own", 7, "kb-own"),
                    knowledge_row("shared", 8, "kb-shared"),
                    knowledge_row("private", 9, "kb-private"),
                    knowledge_row(
                        "deleted", 7, "kb-own", deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
                    ),
                ],
            )
            session.execute(
                insert(search_chunks),
                [
                    chunk_row("own-chunk", 7, "kb-own", "own"),
                    chunk_row("shared-chunk", 8, "kb-shared", "shared"),
                    chunk_row("private-chunk", 9, "kb-private", "private"),
                    chunk_row(
                        "deleted-chunk",
                        7,
                        "kb-own",
                        "own",
                        deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    ),
                ],
            )
        authorizer = ReadAuthorizer({"kb-own": True, "kb-shared": True})
        storage = SQLKnowledgeSearchHydrationStorage(sessions, authorizer)

        knowledge = storage.fetch_knowledge_by_ids(7, ["own", "shared", "private", "deleted"])
        chunks = storage.fetch_chunks_by_ids(
            7, ["own-chunk", "shared-chunk", "private-chunk", "deleted-chunk"]
        )

        assert [row.id for row in knowledge] == ["own", "shared"]
        assert [row.tenant_id for row in knowledge] == [7, 8]
        assert [row.id for row in chunks] == ["own-chunk", "shared-chunk"]
        assert [row.tenant_id for row in chunks] == [7, 8]
        assert ("kb-private", 9) in authorizer.calls
    finally:
        engine.dispose()


def test_hydrator_uses_sql_storage_for_authorized_shared_knowledge():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(insert(search_knowledges), [knowledge_row("doc", 8, "shared-kb")])
            session.execute(insert(search_chunks), [chunk_row("chunk", 8, "shared-kb", "doc")])
        storage = SQLKnowledgeSearchHydrationStorage(
            sessions, ReadAuthorizer({"shared-kb": True})
        )

        results = KnowledgeSearchHydrator(storage).process(
            7, [SearchIndexHit("chunk", "doc", "shared-kb", 0.8)], 1, True
        )

        assert len(results) == 1
        assert results[0].id == "chunk"
        assert results[0].knowledge_title == "doc"
        assert results[0].knowledge_base_id == "shared-kb"
        assert results[0].metadata == {"origin": "test"}
    finally:
        engine.dispose()


def test_citation_children_are_loaded_across_shared_kbs_only_after_authorization():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_chunks),
                [
                    chunk_row("allowed-child", 8, "shared-kb", "doc", parent_chunk_id="parent"),
                    chunk_row("private-child", 9, "private-kb", "private", parent_chunk_id="parent"),
                    chunk_row(
                        "deleted-child",
                        8,
                        "shared-kb",
                        "doc",
                        parent_chunk_id="parent",
                        deleted_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    ),
                ],
            )
        authorizer = ReadAuthorizer({"shared-kb": True})
        storage = SQLKnowledgeSearchHydrationStorage(sessions, authorizer)

        children = storage.fetch_chunks_by_parent_ids(7, ["parent"])

        assert [chunk.id for chunk in children] == ["allowed-child"]
        assert children[0].tenant_id == 8
        assert ("private-kb", 9) in authorizer.calls
    finally:
        engine.dispose()


def test_search_read_policy_is_the_sql_storage_authorizer():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges), [knowledge_row("doc", 8, "shared-kb")]
            )
            session.execute(
                insert(search_chunks), [chunk_row("chunk", 8, "shared-kb", "doc")]
            )
        caller = SearchCaller(7, "user-7", "contributor")
        policy = KnowledgeSearchReadPolicy(
            caller,
            grants=(SearchReadGrant(caller, "shared-kb", 8, "viewer"),),
        )
        storage = SQLKnowledgeSearchHydrationStorage(sessions, policy)

        results = KnowledgeSearchHydrator(storage).process(
            7, [SearchIndexHit("chunk", "doc", "shared-kb", 0.8)], 1, True
        )

        assert [result.id for result in results] == ["chunk"]
    finally:
        engine.dispose()


def test_image_info_lookup_follows_text_descendant_and_deduplicates_urls():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_chunks),
                [
                    chunk_row("document", 8, "shared-kb", "doc", chunk_type="parent_text"),
                    chunk_row("text-child", 8, "shared-kb", "doc", parent_chunk_id="document"),
                    chunk_row(
                        "image-child",
                        8,
                        "shared-kb",
                        "doc",
                        content="OCR",
                        chunk_type="image_ocr",
                        parent_chunk_id="text-child",
                        image_info='[{"url":"blob://figure","caption":"Caption","ocr_text":"OCR"}]',
                        source_locators=[{"type": "pdf", "page": 3}],
                    ),
                ],
            )
        storage = SQLKnowledgeSearchHydrationStorage(sessions, lambda kb_id, owner: True)
        result = SearchHit(
            "document",
            PassageSource("document"),
            0.7,
            source_locators=({"type": "pdf", "page": 3, "quote": "![page](img)"},),
        )

        image_info = storage.enrich_image_info_only([result])

        assert image_info == {
            "document": ImageInfoEnrichment(
                '[{"url":"blob://figure","caption":"Caption","ocr_text":"OCR"}]',
                ({"type": "pdf", "page": 3, "quote": "OCR"},),
            )
        }
    finally:
        engine.dispose()


def test_image_vector_hit_captures_its_image_reference():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges), [knowledge_row("doc", 7, "kb", title="Images")]
            )
            session.execute(
                insert(search_chunks),
                [
                    chunk_row(
                        "image-vector",
                        7,
                        "kb",
                        "doc",
                        chunk_type="image_vector",
                        image_info='[{"url":"blob://image"}]',
                    )
                ],
            )
        storage = SQLKnowledgeSearchHydrationStorage(sessions, lambda kb_id, owner: True)

        result = KnowledgeSearchHydrator(storage).process(
            7,
            [SearchIndexHit("image-vector", "doc", "kb", 0.8)],
            1,
            True,
        )[0]

        assert result.matched_images == (
            {"chunk_id": "image-vector", "knowledge_base_id": "kb", "url": "blob://image"},
        )
    finally:
        engine.dispose()


def test_kb_catalog_loads_shared_metadata_and_skips_deleted_rows():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(knowledge_bases),
                [
                    {
                        "id": "owner-kb",
                        "tenant_id": 8,
                        "type": "faq",
                        "embedding_model_id": "embed-1",
                        "indexing_strategy": {"vector_enabled": True, "keyword_enabled": False},
                        "question_generation_config": {"enabled": True},
                        "vector_store_id": "store-1",
                        "image_processing_config": {"image_vector_enabled": True},
                        "deleted_at": None,
                    },
                    {
                        "id": "deleted-kb",
                        "tenant_id": 8,
                        "type": "document",
                        "embedding_model_id": "embed-2",
                        "indexing_strategy": None,
                        "question_generation_config": None,
                        "vector_store_id": None,
                        "image_processing_config": None,
                        "deleted_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
                    },
                ],
            )

        catalog = SQLKnowledgeBaseSearchCatalog(sessions)
        rows = catalog.get_by_ids(["owner-kb", "deleted-kb"])

        assert rows == (
            KnowledgeBaseSearchInfo(
                id="owner-kb",
                tenant_id=8,
                knowledge_type="faq",
                embedding_model_id="embed-1",
                vector_enabled=True,
                keyword_enabled=False,
                question_generation_enabled=True,
                vector_store_id="store-1",
                embedding_identity="embed-1",
                image_vector_enabled=True,
            ),
        )
        assert catalog.get_by_ids([]) == ()
    finally:
        engine.dispose()


def test_kb_catalog_applies_go_defaults_for_null_and_invalid_indexing_strategy():
    engine, sessions = make_store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(knowledge_bases),
                [
                    {
                        "id": "null-strategy",
                        "tenant_id": 7,
                        "indexing_strategy": None,
                    },
                    {
                        "id": "empty-strategy",
                        "tenant_id": 7,
                        "indexing_strategy": {},
                    },
                ],
            )

        rows = SQLKnowledgeBaseSearchCatalog(sessions).get_by_ids(
            ["null-strategy", "empty-strategy"]
        )

        policies = {
            row.id: (row.vector_enabled, row.keyword_enabled) for row in rows
        }
        assert policies == {
            "null-strategy": (True, True),
            "empty-strategy": (False, False),
        }
    finally:
        engine.dispose()


def test_kb_catalog_honors_cancellation_before_database_access():
    from threading import Event

    import pytest

    from rag_agentic.application.repository.knowledge_search import (
        KnowledgeSearchCatalogCancelledError,
    )

    event = Event()
    event.set()
    with pytest.raises(KnowledgeSearchCatalogCancelledError):
        SQLKnowledgeBaseSearchCatalog(lambda: None).get_by_ids(
            ["kb"], cancellation_event=event
        )
