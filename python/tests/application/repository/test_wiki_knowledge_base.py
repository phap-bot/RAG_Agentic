from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.wiki_knowledge_base import (
    SQLWikiKnowledgeBaseRepository,
    knowledge_bases,
    metadata,
)


def test_sql_wiki_capability_lookup_is_tenant_scoped_and_excludes_deleted_rows():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(insert(knowledge_bases), [
            {
                "id": "kb-a",
                "tenant_id": 1,
                "indexing_strategy": {"wiki_enabled": True},
                "deleted_at": None,
            },
            {
                "id": "kb-b",
                "tenant_id": 2,
                "indexing_strategy": {"wiki_enabled": True},
                "deleted_at": None,
            },
            {
                "id": "kb-deleted",
                "tenant_id": 1,
                "indexing_strategy": {"wiki_enabled": True},
                "deleted_at": datetime.now(timezone.utc),
            },
        ])

    repository = SQLWikiKnowledgeBaseRepository(sessions)

    assert repository.get_wiki_capability(1, "kb-a") == {
        "id": "kb-a",
        "tenant_id": 1,
        "indexing_strategy": {"wiki_enabled": True},
    }
    assert repository.get_wiki_capability(1, "kb-b") is None
    assert repository.get_wiki_capability(1, "kb-deleted") is None
    assert repository.get_wiki_capability(0, "kb-a") is None
    assert repository.get_wiki_capability(1, "") is None
