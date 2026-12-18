from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.graph_search import (
    GRAPH_SEARCH_MAX_CONTENT_RUNES,
    SQLGraphSearchEvidenceRepository,
)
from rag_agentic.application.repository.knowledge_search import (
    KnowledgeSearchStorageError,
    metadata,
    search_chunks,
    search_knowledges,
)


def _knowledge(identifier, tenant_id=7, kb_id="kb", **overrides):
    return {
        "id": identifier,
        "tenant_id": tenant_id,
        "knowledge_base_id": kb_id,
        "parse_status": "completed",
        "title": f"Title {identifier}",
        "description": "",
        "source": "",
        "channel": "api",
        "file_name": f"{identifier}.txt",
        "enable_status": "enabled",
        "metadata": {},
        "custom_metadata": {},
        "deleted_at": None,
    } | overrides


def _chunk(identifier, knowledge_id, tenant_id=7, kb_id="kb", **overrides):
    return {
        "id": identifier,
        "tenant_id": tenant_id,
        "knowledge_base_id": kb_id,
        "knowledge_id": knowledge_id,
        "content": f"Content {identifier}",
        "content_revision": 0,
        "chunk_index": 3,
        "is_enabled": True,
        "index_status": "ready",
        "start_at": 10,
        "end_at": 20,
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
    } | overrides


def _store():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, sessionmaker(bind=engine)


def test_graph_evidence_requires_exact_live_enabled_document_and_workspace():
    engine, sessions = _store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges),
                [
                    _knowledge("doc-live"),
                    _knowledge("doc-disabled", enable_status="disabled"),
                    _knowledge("doc-deleting", parse_status="deleting"),
                    _knowledge("doc-deleted", deleted_at=datetime.now(timezone.utc)),
                    _knowledge("doc-other-tenant", tenant_id=8),
                    _knowledge("doc-other-kb", kb_id="other"),
                ],
            )
            session.execute(
                insert(search_chunks),
                [
                    _chunk("c1", "doc-live", content="source one"),
                    _chunk("c2", "doc-live", content="source two"),
                    _chunk("c-off", "doc-live", is_enabled=False),
                    _chunk("c-stale", "doc-live", index_status="stale"),
                    _chunk("c-deleted", "doc-live", deleted_at=datetime.now(timezone.utc)),
                    _chunk("c-disabled-doc", "doc-disabled"),
                    _chunk("c-deleting-doc", "doc-deleting"),
                    _chunk("c-deleted-doc", "doc-deleted"),
                    _chunk("c-other-tenant", "doc-other-tenant", tenant_id=8),
                    _chunk("c-other-kb", "doc-other-kb", kb_id="other"),
                ],
            )

        repository = SQLGraphSearchEvidenceRepository(sessions)
        rows = repository.get_graph_source_chunks(
            7,
            "kb",
            (
                "c1",
                "c2",
                "c-off",
                "c-stale",
                "c-deleted",
                "c-disabled-doc",
                "c-deleting-doc",
                "c-deleted-doc",
                "c-other-tenant",
                "c-other-kb",
            ),
        )

        assert [row.id for row in rows] == ["c1", "c2"]
        assert rows[0].knowledge_id == "doc-live"
        assert rows[0].tenant_id == 7 and rows[0].knowledge_base_id == "kb"
        assert rows[0].chunk_index == 3 and rows[0].start_at == 10
    finally:
        engine.dispose()


def test_graph_evidence_clips_content_and_title_before_return():
    engine, sessions = _store()
    try:
        with sessions.begin() as session:
            session.execute(
                insert(search_knowledges),
                [_knowledge("doc", title="題" * 513)],
            )
            session.execute(
                insert(search_chunks),
                [
                    _chunk(
                        "large",
                        "doc",
                        content="中" * (GRAPH_SEARCH_MAX_CONTENT_RUNES + 80),
                    )
                ],
            )
        row = SQLGraphSearchEvidenceRepository(sessions).get_graph_source_chunks(
            7, "kb", ["large"]
        )[0]
        assert len(row.content) == GRAPH_SEARCH_MAX_CONTENT_RUNES
        assert row.content_truncated
        assert len(row.title) == 512 and row.title_truncated
    finally:
        engine.dispose()


def test_graph_evidence_handles_empty_deduplicated_ids_and_invalid_scope():
    engine, sessions = _store()
    try:
        repository = SQLGraphSearchEvidenceRepository(sessions)
        assert repository.get_graph_source_chunks(7, "kb", []) == ()
        assert repository.get_graph_source_chunks(7, "kb", ["", ""]) == ()
        for args in ((0, "kb", ["c"]), (7, "", ["c"])):
            with pytest.raises(ValueError, match="invalid graph evidence scope"):
                repository.get_graph_source_chunks(*args)
        with pytest.raises(ValueError, match="invalid graph evidence scope"):
            repository.get_graph_source_chunks(7, "kb", [str(i) for i in range(513)])
    finally:
        engine.dispose()


def test_graph_evidence_wraps_storage_errors_without_partial_rows():
    class BrokenSession:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def execute(self, _statement):
            raise RuntimeError("database credentials must stay private")

    repository = SQLGraphSearchEvidenceRepository(lambda: BrokenSession())
    with pytest.raises(KnowledgeSearchStorageError, match="validate graph source chunks") as error:
        repository.get_graph_source_chunks(7, "kb", ["c"])
    assert "credentials" not in str(error.value)
