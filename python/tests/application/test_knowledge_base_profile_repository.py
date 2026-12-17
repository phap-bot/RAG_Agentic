from datetime import UTC, datetime

from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository import knowledge_base_profile as schema
from rag_agentic.application.repository.knowledge_base_profile import (
    SQLKnowledgeBaseProfileRepository,
)


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    schema._metadata.create_all(engine)
    return engine, SQLKnowledgeBaseProfileRepository(sessionmaker(bind=engine))


def test_profile_reads_are_tenant_scoped_and_filter_ineligible_documents() -> None:
    engine, repository = _repository()
    with sessionmaker(bind=engine).begin() as session:
        for row in [
            {
                "id": "kb-1",
                "tenant_id": 7,
                "name": "Team docs",
                "type": "document",
                "profile_config": {"enabled": True},
            },
            {
                "id": "kb-other-tenant",
                "tenant_id": 8,
                "name": "Private docs",
                "type": "document",
            },
        ]:
            session.execute(insert(schema._knowledge_bases).values(**row))
        for row in [
            {
                "id": "included",
                "tenant_id": 7,
                "knowledge_base_id": "kb-1",
                "title": "Visible",
                "created_at": datetime(2026, 1, 1, tzinfo=UTC),
                "parse_status": "completed",
                "enable_status": "enabled",
                "profile": {"gist": "Short gist", "topics": ["RAG"]},
            },
            {
                "id": "finalizing",
                "tenant_id": 7,
                "knowledge_base_id": "kb-1",
                "title": "Still processing",
                "created_at": datetime(2026, 1, 2, tzinfo=UTC),
                "parse_status": "finalizing",
                "enable_status": "enabled",
            },
            {
                "id": "processing",
                "tenant_id": 7,
                "knowledge_base_id": "kb-1",
                "parse_status": "processing",
                "enable_status": "enabled",
            },
            {
                "id": "disabled",
                "tenant_id": 7,
                "knowledge_base_id": "kb-1",
                "parse_status": "completed",
                "enable_status": "disabled",
            },
            {
                "id": "other-tenant-doc",
                "tenant_id": 8,
                "knowledge_base_id": "kb-1",
                "parse_status": "completed",
                "enable_status": "enabled",
            },
        ]:
            session.execute(insert(schema._knowledges).values(**row))
        session.execute(
            insert(schema._knowledge_tags),
            [{"id": "tag-1", "name": "Ops"}, {"id": "tag-2", "name": "Search"}],
        )
        session.execute(
            insert(schema._knowledge_tag_relations),
            [
                {"knowledge_id": "included", "tag_id": "tag-2"},
                {"knowledge_id": "included", "tag_id": "tag-1"},
            ],
        )

    assert repository.get_knowledge_base(7, "kb-1")["profile_config"] == {
        "enabled": True
    }
    assert repository.get_knowledge_base(8, "kb-1") is None
    assert [row.id for row in repository.list_knowledge_profile_rows(7, "kb-1")] == [
        "included",
        "finalizing",
    ]
    assert repository.get_knowledge_tags(["included"]) == {
        "included": ["Ops", "Search"]
    }


def test_profile_update_changes_generated_column_without_touching_settings() -> None:
    engine, repository = _repository()
    with sessionmaker(bind=engine).begin() as session:
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-1",
                tenant_id=7,
                name="Team docs",
                type="document",
                summary_model_id="summary-1",
                profile_config={
                    "enabled": True,
                    "custom_instructions": "Keep it short",
                },
                generated_profile={"gist": "old"},
            )
        )

    repository.update_generated_profile(
        "kb-1", {"gist": "new", "status": "ready", "stats": {"document_count": 2}}
    )

    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledge_bases)).mappings().one()
    assert row["generated_profile"]["gist"] == "new"
    assert row["profile_config"] == {
        "enabled": True,
        "custom_instructions": "Keep it short",
    }
    assert row["summary_model_id"] == "summary-1"
