from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.memory import (
    MemoryReadRepository,
    memory_items,
    memory_subjects,
    metadata,
)
from rag_agentic.models.memory import MemoryScope


@pytest.fixture
def repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(engine)
    now = datetime.now(timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(memory_subjects),
            [
                {
                    "id": "subject-1",
                    "tenant_id": 1,
                    "subject_id": "alice",
                    "enabled": True,
                    "block_text": "About Alice",
                    "item_count": 3,
                },
                {
                    "id": "subject-2",
                    "tenant_id": 2,
                    "subject_id": "alice",
                    "enabled": False,
                    "block_text": "Other workspace",
                    "item_count": 1,
                },
            ],
        )
        records = [
            _item("profile", "profile", "works on RAG", "profile", 4, now),
            _item("pref", "preference", "prefers concise answers", "preference", 5, now),
            _item("explicit", "fact", "remember this fact", "explicit", 2, now),
            _item("old", "fact", "superseded data", "manual", 5, now, status="superseded"),
            _item(
                "expired",
                "fact",
                "expired task",
                "manual",
                5,
                now,
                expires_at=now - timedelta(seconds=1),
            ),
            _item(
                "other-tenant",
                "fact",
                "other user's data",
                "manual",
                5,
                now,
                tenant_id=2,
            ),
        ]
        session.execute(insert(memory_items), records)
    yield MemoryReadRepository(sessions)
    engine.dispose()


def _item(
    item_id,
    kind,
    content,
    origin,
    importance,
    valid_from,
    *,
    status="active",
    expires_at=None,
    tenant_id=1,
):
    return {
        "id": item_id,
        "tenant_id": tenant_id,
        "subject_id": "alice",
        "kind": kind,
        "content": content,
        "topic": "",
        "normalized_key": "",
        "importance": importance,
        "origin": origin,
        "status": status,
        "source_session_id": None,
        "source_message_id": None,
        "valid_from": valid_from,
        "invalid_at": None,
        "expires_at": expires_at,
        "replaces_id": "",
        "superseded_by": None,
        "last_used_at": None,
        "use_count": 0,
        "created_at": valid_from,
        "updated_at": valid_from,
    }


def test_get_subject_and_list_items_are_tenant_subject_scoped(repository):
    subject = repository.get_subject(MemoryScope(1, "alice"))
    assert subject is not None
    assert subject.block_text == "About Alice"
    assert repository.get_subject(MemoryScope(3, "alice")) is None

    rows, total = repository.list_items(MemoryScope(1, "alice"), limit=2)
    assert total == 5
    assert len(rows) == 2
    assert {item.id for item in rows}.issubset(
        {"profile", "pref", "explicit", "old", "expired"}
    )


def test_active_recall_filters_status_expiry_and_orders_by_importance(repository):
    items = repository.list_active_by_kinds(
        MemoryScope(1, "alice"), ["fact", "preference"]
    )
    assert [item.id for item in items] == ["pref", "explicit"]
    assert repository.list_active_by_kinds(MemoryScope(1, "alice"), []) == []
    assert len(repository.list_active_by_kinds(MemoryScope(1, "alice"), ["fact"], 1)) == 1


def test_resident_query_includes_all_explicit_items_but_only_resident_kinds(repository):
    items = repository.list_active_resident(MemoryScope(1, "alice"))
    assert {item.id for item in items} == {"profile", "pref", "explicit"}


def test_list_items_count_filter_and_offset_are_consistent(repository):
    rows, total = repository.list_items(
        MemoryScope(1, "alice"), status="active", limit=1, offset=1
    )
    assert total == 4
    assert len(rows) == 1


@pytest.mark.parametrize("scope", [MemoryScope(0, "alice"), MemoryScope(1, "")])
def test_reads_reject_invalid_scope_before_query(repository, scope):
    with pytest.raises(ValueError, match="memory scope"):
        repository.get_subject(scope)
