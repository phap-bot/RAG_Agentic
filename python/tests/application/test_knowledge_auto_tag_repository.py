from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository import knowledge_auto_tag as schema
from rag_agentic.application.repository.knowledge_auto_tag import (
    SQLKnowledgeAutoTagRepository,
)


@pytest.fixture
def repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    schema._metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    now = datetime.now(UTC)
    with sessions.begin() as session:
        session.execute(
            insert(schema._knowledges).values(
                id="doc-1",
                tenant_id=7,
                knowledge_base_id="kb-1",
                file_name="guide.pdf",
                description="summary",
                parse_status="finalizing",
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-1",
                tenant_id=7,
                type="document",
                summary_model_id="model-1",
                auto_tag_config={"enabled": True},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_tags),
            [
                {
                    "id": "tag-late",
                    "seq_id": 2,
                    "tenant_id": 7,
                    "knowledge_base_id": "kb-1",
                    "name": "Later",
                    "sort_order": 0,
                    "created_at": now,
                    "deleted_at": None,
                },
                {
                    "id": "tag-first",
                    "seq_id": 1,
                    "tenant_id": 7,
                    "knowledge_base_id": "kb-1",
                    "name": "First",
                    "sort_order": 0,
                    "created_at": now,
                    "deleted_at": None,
                },
                {
                    "id": "tag-other-tenant",
                    "seq_id": 3,
                    "tenant_id": 8,
                    "knowledge_base_id": "kb-1",
                    "name": "Private",
                    "sort_order": -1,
                    "created_at": now,
                    "deleted_at": None,
                },
                {
                    "id": "tag-deleted",
                    "seq_id": 4,
                    "tenant_id": 7,
                    "knowledge_base_id": "kb-1",
                    "name": "Deleted",
                    "sort_order": -1,
                    "created_at": now,
                    "deleted_at": now,
                },
            ],
        )
        session.execute(
            insert(schema._chunks),
            [
                {
                    "id": "text-1",
                    "tenant_id": 7,
                    "knowledge_id": "doc-1",
                    "content": "body",
                    "chunk_index": 0,
                    "start_at": 10,
                    "parent_chunk_id": "",
                    "chunk_type": "text",
                    "deleted_at": None,
                },
                {
                    "id": "ocr-1",
                    "tenant_id": 7,
                    "knowledge_id": "doc-1",
                    "content": "ocr",
                    "chunk_index": 1,
                    "start_at": 0,
                    "parent_chunk_id": "text-1",
                    "chunk_type": "image_ocr",
                    "deleted_at": None,
                },
                {
                    "id": "summary-1",
                    "tenant_id": 7,
                    "knowledge_id": "doc-1",
                    "content": "ignored",
                    "chunk_index": 2,
                    "start_at": 20,
                    "parent_chunk_id": "",
                    "chunk_type": "summary",
                    "deleted_at": None,
                },
            ],
        )
    yield SQLKnowledgeAutoTagRepository(sessions), sessions
    engine.dispose()


def test_repository_scopes_records_and_returns_stable_candidate_prefix(repository):
    repo, _sessions = repository

    assert repo.get_auto_tag_knowledge(8, "doc-1") is None
    assert repo.get_auto_tag_knowledge_base(8, "kb-1") is None
    candidates, total = repo.list_auto_tag_candidates(7, "kb-1", 1)
    assert candidates == ({"id": "tag-late", "name": "Later"},)
    assert total == 2


def test_repository_projects_only_requested_live_chunk_types(repository):
    repo, _sessions = repository

    chunks = repo.list_auto_tag_chunks(
        7, "doc-1", ("text", "image_ocr", "image_caption")
    )

    assert [(chunk.id, chunk.chunk_type) for chunk in chunks] == [
        ("text-1", "text"),
        ("ocr-1", "image_ocr"),
    ]


def test_repository_validates_scope_and_inserts_relations_idempotently(repository):
    repo, sessions = repository

    repo.add_knowledge_tag_relations(7, "kb-1", "doc-1", ("tag-first", "tag-first"))
    repo.add_knowledge_tag_relations(7, "kb-1", "doc-1", ("tag-first",))
    with sessions() as session:
        relations = session.execute(
            select(schema._knowledge_tag_relations)
        ).mappings().all()
    assert len(relations) == 1
    assert relations[0]["knowledge_id"] == "doc-1"
    assert relations[0]["tag_id"] == "tag-first"
    assert relations[0]["created_at"] is not None

    with pytest.raises(ValueError, match="knowledge does not belong"):
        repo.add_knowledge_tag_relations(8, "kb-1", "doc-1", ("tag-first",))
    with pytest.raises(ValueError, match="tags do not belong"):
        repo.add_knowledge_tag_relations(7, "kb-1", "doc-1", ("tag-other-tenant",))


def test_repository_refuses_to_attach_tags_after_knowledge_becomes_inactive(repository):
    repo, sessions = repository
    with sessions.begin() as session:
        session.execute(
            schema._knowledges.update()
            .where(schema._knowledges.c.id == "doc-1")
            .values(parse_status="cancelled")
        )

    with pytest.raises(ValueError, match="knowledge does not belong"):
        repo.add_knowledge_tag_relations(7, "kb-1", "doc-1", ("tag-first",))
