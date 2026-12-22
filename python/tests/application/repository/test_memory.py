from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.memory import (
    MemoryGenerationChangedError,
    MemoryConflictError,
    MemoryPreviouslyForgottenError,
    MemoryRepository,
    memory_items,
    memory_subjects,
    metadata,
)
from rag_agentic.models.memory import (
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_PENDING,
    MEMORY_STATUS_SUPERSEDED,
    MemoryItem,
    MemoryScope,
    memory_fingerprint,
    normalize_memory_for_match,
)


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
                    "extraction_state": {
                        "generation": "generation-old",
                        "lease_id": "lease-123",
                        "lease_until": "2099-01-01T00:00:00+00:00",
                    },
                    "pending_sessions": ["session-a"],
                    "extract_scheduled_at": datetime(2098, 1, 1, tzinfo=timezone.utc),
                },
                {
                    "id": "subject-2",
                    "tenant_id": 2,
                    "subject_id": "alice",
                    "enabled": False,
                    "block_text": "Other workspace",
                    "item_count": 1,
                    "extraction_state": None,
                    "pending_sessions": None,
                    "extract_scheduled_at": None,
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
    yield MemoryRepository(sessions)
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
    assert subject.pending_sessions == ("session-a",)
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


def test_ensure_subject_is_idempotent_and_preserves_existing_state(repository):
    scope = MemoryScope(1, "new-user")
    created = repository.ensure_subject(scope)
    assert created.enabled
    assert created.item_count == 0
    assert repository.ensure_subject(scope) == created


def test_disabling_subject_changes_generation_and_clears_worker_lease(repository):
    scope = MemoryScope(1, "alice")
    original = repository.get_subject(scope)
    assert original is not None
    assert original.extraction_state.generation == "generation-old"
    assert original.extraction_state.lease_id == "lease-123"

    repository.update_subject_enabled(scope, False)
    disabled = repository.get_subject(scope)
    assert disabled is not None
    assert not disabled.enabled
    assert disabled.extraction_state.generation
    assert disabled.extraction_state.lease_id == ""
    assert disabled.extraction_state.lease_until is None
    assert disabled.extract_scheduled_at is None
    first_generation = disabled.extraction_state.generation

    repository.update_subject_enabled(scope, False)
    assert repository.get_subject(scope).extraction_state.generation == first_generation
    repository.update_subject_enabled(scope, True)
    enabled = repository.get_subject(scope)
    assert enabled.enabled
    assert enabled.extraction_state.generation == first_generation


def test_subject_block_write_obeys_generation_fence(repository):
    scope = MemoryScope(1, "alice")
    repository.update_subject_block(scope, "fresh", 2)
    fresh = repository.get_subject(scope)
    assert fresh.block_text == "fresh"
    assert fresh.item_count == 2

    repository.update_subject_enabled(scope, False)
    with pytest.raises(MemoryGenerationChangedError, match="generation changed"):
        repository.update_subject_block(scope.with_generation(""), "stale", 99)
    assert repository.get_subject(scope).block_text == "fresh"


def test_save_item_applies_scope_and_replays_same_live_item_idempotently(repository):
    scope = MemoryScope(1, "alice")
    item = MemoryItem(
        id="", tenant_id=99, subject_id="wrong", kind="fact", content="Uses PostgreSQL",
        normalized_key="database", importance=4,
    )
    saved = repository.save_item(scope, item)
    assert saved.id
    assert saved.tenant_id == 1
    assert saved.subject_id == "alice"
    assert saved.status == MEMORY_STATUS_ACTIVE
    assert saved.valid_from is not None

    replay = MemoryItem(
        id="different-id", tenant_id=1, subject_id="alice", kind="fact",
        content="Uses PostgreSQL", normalized_key="database", importance=5,
    )
    assert repository.save_item(scope, replay).id == saved.id
    rows, total = repository.list_items(scope)
    assert total == 6
    assert sum(row.normalized_key == "database" for row in rows) == 1


def test_pending_replacement_keeps_confirmed_item_until_new_proposal_is_confirmed(repository):
    scope = MemoryScope(1, "alice")
    active = repository.save_item(
        scope,
        MemoryItem("", 1, "alice", "fact", "uses MySQL", normalized_key="database"),
    )
    first = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "moving to PostgreSQL", normalized_key="database",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=active.id,
        pending_limit=2,
    )
    second = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "moved to PostgreSQL", normalized_key="database",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=first.id,
        pending_limit=2,
    )
    assert first.replaces_id == active.id
    assert second.replaces_id == active.id
    active_items, _ = repository.list_items(scope, status=MEMORY_STATUS_ACTIVE)
    assert active.id in {saved_item.id for saved_item in active_items}
    rows, _ = repository.list_items(scope)
    statuses = {row.id: row.status for row in rows}
    assert statuses[first.id] == MEMORY_STATUS_SUPERSEDED
    assert statuses[active.id] == MEMORY_STATUS_ACTIVE
    assert statuses[second.id] == MEMORY_STATUS_PENDING


def test_active_successor_supersedes_pending_chain_and_replay_resolves_successor(repository):
    scope = MemoryScope(1, "alice")
    old = repository.save_item(
        scope, MemoryItem("", 1, "alice", "fact", "old wording", normalized_key="topic")
    )
    proposal = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "proposal", normalized_key="topic",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=old.id,
    )
    successor = repository.save_item(
        scope,
        MemoryItem("", 1, "alice", "fact", "confirmed wording", normalized_key="topic"),
        replaces_id=proposal.id,
    )
    retry = repository.save_item(
        scope,
        MemoryItem("retry", 1, "alice", "fact", "confirmed wording", normalized_key="topic"),
        replaces_id=old.id,
    )
    assert retry.id == successor.id
    rows, _ = repository.list_items(scope)
    statuses = {row.id: row.status for row in rows}
    assert statuses[old.id] == MEMORY_STATUS_SUPERSEDED
    assert statuses[proposal.id] == MEMORY_STATUS_SUPERSEDED
    assert statuses[successor.id] == MEMORY_STATUS_ACTIVE


def test_pending_limit_archives_oldest_proposals_and_rolls_back_failed_archive(repository):
    scope = MemoryScope(1, "alice")
    saved = []
    for index in range(3):
        saved.append(
            repository.save_item(
                scope,
                MemoryItem(
                    "", 1, "alice", "fact", f"proposal {index}", normalized_key=f"p{index}",
                    status=MEMORY_STATUS_PENDING,
                ),
                pending_limit=2,
            )
        )
    rows, _ = repository.list_items(scope)
    statuses = {row.id: row.status for row in rows}
    assert statuses[saved[0].id] == MEMORY_STATUS_ARCHIVED
    assert statuses[saved[1].id] == MEMORY_STATUS_PENDING
    assert statuses[saved[2].id] == MEMORY_STATUS_PENDING

    with repository._sessions.begin() as session:
        session.connection().exec_driver_sql(
            "CREATE TRIGGER fail_pending_archive BEFORE UPDATE OF status ON memory_items "
            "WHEN NEW.status = 'archived' BEGIN SELECT RAISE(ABORT, 'archive failure'); END"
        )
    before_count = repository.list_items(scope)[1]
    with pytest.raises(Exception, match="archive failure"):
        repository.save_item(
            scope,
            MemoryItem("", 1, "alice", "fact", "proposal 3", normalized_key="p3", status=MEMORY_STATUS_PENDING),
            pending_limit=2,
        )
    assert repository.list_items(scope)[1] == before_count


def test_save_checks_forgotten_content_and_recent_source_message(repository):
    scope = MemoryScope(1, "alice")
    fingerprint = memory_fingerprint("Never remember this phrase")
    repository.add_tombstone(
        scope, topic="", fingerprint=fingerprint, source_message_id="source-1"
    )
    assert repository.has_tombstone(scope, fingerprint)
    assert repository.has_tombstone_for_message(
        scope, "source-1", timedelta(hours=1)
    )
    tombstones = repository.list_tombstones(scope)
    assert len(tombstones) == 1
    assert tombstones[0].fingerprint == fingerprint
    assert not hasattr(tombstones[0], "content")

    with pytest.raises(MemoryPreviouslyForgottenError, match="previously forgotten"):
        repository.save_item(
            scope,
            MemoryItem("", 1, "alice", "fact", "Never remember this phrase", normalized_key="secret"),
        )
    with pytest.raises(MemoryPreviouslyForgottenError, match="recently rejected"):
        repository.save_item(
            scope,
            MemoryItem(
                "", 1, "alice", "fact", "A different phrasing", normalized_key="secret",
                origin="extracted", source_message_id="source-1",
            ),
        )


def test_fingerprint_normalization_matches_case_whitespace_and_punctuation():
    assert normalize_memory_for_match("  PostgreSQL, 17!\n") == "postgresql17"
    assert memory_fingerprint("PostgreSQL, 17!") == memory_fingerprint("postgresql 17")
    # Go uses context-free rune lowercasing; Python's whole-string lower()
    # would convert the final capital sigma to final-sigma (\u03c2).
    assert normalize_memory_for_match("ΟΣ") == "οσ"
    assert normalize_memory_for_match("İ") == "i"


def test_save_rejects_stale_generation_and_missing_replacement_without_writes(repository):
    scope = MemoryScope(1, "alice")
    original_count = repository.list_items(scope)[1]
    with pytest.raises(MemoryGenerationChangedError, match="generation changed"):
        repository.save_item(
            scope.with_generation("stale-generation"),
            MemoryItem("", 1, "alice", "fact", "stale write", normalized_key="stale"),
        )
    with pytest.raises(MemoryConflictError, match="target not found"):
        repository.save_item(
            scope,
            MemoryItem("", 1, "alice", "fact", "orphan replacement", normalized_key="orphan"),
            replaces_id="missing-item",
        )
    assert repository.list_items(scope)[1] == original_count
