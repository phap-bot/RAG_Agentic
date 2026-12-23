from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository import temporary_document
from rag_agentic.application.repository.temporary_document import (
    SQLTemporaryDocumentRepository,
)


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    temporary_document.metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    return sessions, SQLTemporaryDocumentRepository(sessions)


def test_get_by_id_scopes_by_tenant_but_allows_parent_session_document():
    sessions, repository = _repository()
    now = datetime(2026, 8, 1, tzinfo=timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(temporary_document.temporary_documents),
            [
                {
                    "id": "doc-1",
                    "tenant_id": 7,
                    "session_id": "parent-session",
                    "resource_ref": "local://tenant/report",
                    "file_name": "report.pdf",
                    "file_type": ".pdf",
                    "mime_type": "application/pdf",
                    "file_size": 2048,
                    "status": "ready",
                    "content": "# Parsed report",
                    "chunks": [],
                    "image_refs": [{"url": "local://tenant/page-1.png"}],
                    "token_count": 900,
                    "chunk_count": 4,
                    "expires_at": now,
                    "deleted_at": None,
                },
                {
                    "id": "deleted-doc",
                    "tenant_id": 7,
                    "session_id": "parent-session",
                    "resource_ref": "local://tenant/deleted",
                    "file_name": "deleted.pdf",
                    "file_type": ".pdf",
                    "mime_type": "application/pdf",
                    "file_size": 100,
                    "status": "ready",
                    "content": "",
                    "chunks": [],
                    "image_refs": [],
                    "token_count": 0,
                    "chunk_count": 0,
                    "expires_at": now,
                    "deleted_at": now,
                },
            ],
        )

    row = repository.get_by_id(7, "doc-1")
    assert row is not None
    assert row["session_id"] == "parent-session"
    assert row["resource_ref"] == "local://tenant/report"
    assert row["content"] == "# Parsed report"
    assert row["image_refs"] == [{"url": "local://tenant/page-1.png"}]
    assert row["token_count"] == 900
    assert repository.get_by_id(8, "doc-1") is None
    assert repository.get_by_id(7, "deleted-doc") is None


def test_get_by_id_returns_none_for_missing_or_invalid_scope():
    _, repository = _repository()
    assert repository.get_by_id(7, "missing") is None
    assert repository.get_by_id(0, "doc-1") is None
    assert repository.get_by_id(7, "") is None
