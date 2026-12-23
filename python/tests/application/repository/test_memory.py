from datetime import datetime, timedelta, timezone
from contextlib import nullcontext

import pytest
from sqlalchemy import create_engine, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.memory import (
    MemoryConflictError,
    MemoryExtractionLeaseLostError,
    MemoryGenerationChangedError,
    MemoryItemNotFoundError,
    MemoryPreviouslyForgottenError,
    MemoryRepository,
    memory_items,
    memory_item_embeddings,
    memory_extraction_sessions,
    memory_topic_stats,
    memory_subjects,
    memory_tombstones,
    metadata,
)
from rag_agentic.application.memory_extraction import (
    MemoryExtractionDecision,
    TranscriptLine,
    TranscriptSegment,
    apply_extraction_decisions,
)
from rag_agentic.models.memory import (
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_PENDING,
    MEMORY_STATUS_SUPERSEDED,
    MemoryItem,
    MemoryDocAffinity,
    MemoryExtractionFailure,
    MemoryMessageCursor,
    MemoryScope,
    memory_fingerprint,
    normalize_topic_key,
    normalize_memory_for_match,
)
from rag_agentic.application.memory_embeddings import encode_embedding


def test_document_affinity_is_scoped_counted_and_deletable(repository):
    scope = MemoryScope(1, "alice", generation="generation-old")
    ref = MemoryDocAffinity("", 1, "alice", "doc-1", "kb-1", "Runbook")
    repository.bump_document_affinity(scope, [ref])
    familiar, total = repository.list_familiar_documents(scope)
    assert total == 0
    assert familiar == []

    repository.bump_document_affinity(scope, [ref])
    familiar, total = repository.list_familiar_documents(scope)
    assert total == 1
    assert familiar[0].title == "Runbook"
    assert familiar[0].hits == 2
    assert repository.document_affinity(scope, ["doc-1", "missing"]) == {"doc-1": 2}
    assert repository.document_affinity(MemoryScope(2, "alice"), ["doc-1"]) == {}

    repository.delete_document_affinity(scope, familiar[0].id)
    assert repository.document_affinity(scope, ["doc-1"]) == {}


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


def test_item_management_repository_reads_and_capacity_are_scope_bound(repository):
    scope = MemoryScope(1, "alice")
    assert repository.get_item(scope, "profile").content == "works on RAG"
    assert repository.get_item(scope, "other-tenant") is None

    pending = repository.save_item(
        scope,
        MemoryItem(
            id="pending-fact",
            tenant_id=1,
            subject_id="alice",
            kind="fact",
            content="Uses PostgreSQL",
            normalized_key="database",
            status=MEMORY_STATUS_PENDING,
        ),
    )
    assert repository.find_active_by_key(scope, "database").id == pending.id
    assert pending in repository.list_live(scope, "fact")
    assert repository.count_active(scope) == 4

    assert repository.archive_lowest_ranked(scope, 2) == 2
    assert repository.count_active(scope) == 2
    assert repository.get_item(scope, pending.id).status == MEMORY_STATUS_PENDING


def test_vector_search_ranks_full_active_scope_and_filters_model_and_threshold(repository):
    scope = MemoryScope(1, "alice")
    now = datetime.now(timezone.utc)
    with repository._sessions.begin() as session:
        session.execute(
            insert(memory_items).values(
                _item("low-importance-match", "fact", "semantic match", "manual", 1, now)
            )
        )
    repository.upsert_item_embedding(scope, "profile", "memory-embed", (0.0, 1.0))
    repository.upsert_item_embedding(
        scope, "low-importance-match", "memory-embed", (1.0, 0.0)
    )
    repository.upsert_item_embedding(scope, "pref", "other-model", (1.0, 0.0))

    hits = repository.search_items_by_vector(
        scope,
        (1.0, 0.0),
        model_id="memory-embed",
        kinds=("fact", "profile", "preference"),
        limit=15,
        min_score=0.5,
    )

    assert [item.id for item in hits] == ["low-importance-match"]
    assert {
        item.id for item in repository.items_missing_embeddings(scope, "memory-embed")
    } == {"pref", "explicit", "expired"}


def test_postgres_halfvec_search_uses_database_order_and_returns_scoped_items(
    repository, monkeypatch
):
    scope = MemoryScope(1, "alice")
    with repository._sessions() as session:
        item = session.execute(
            select(memory_items).where(memory_items.c.id == "profile")
        ).mappings().one()
    calls = []

    class _Result:
        def __init__(self, rows=(), rowcount=0):
            self.rows = rows
            self.rowcount = rowcount

        def mappings(self):
            return self

        def all(self):
            return self.rows

    class _Connection:
        class _Dialect:
            name = "postgresql"

        dialect = _Dialect()

    class _Session:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def get_bind(self):
            return _Connection()

        def connection(self):
            return self

        def begin(self):
            return nullcontext()

        def execute(self, statement, params):
            calls.append((str(statement), params))
            query = str(statement)
            if query.startswith("SELECT item_id, vector"):
                return _Result(
                    [{"item_id": "profile", "vector": encode_embedding((0.5, 0.5))}]
                )
            if query.startswith("UPDATE memory_item_embeddings"):
                return _Result(rowcount=1)
            return _Result([item])

    monkeypatch.setattr(
        "rag_agentic.application.repository.memory.inspect",
        lambda _connection: type(
            "_Inspector", (), {"get_columns": lambda _self, _table: [{"name": "embedding"}]}
        )(),
    )
    repository._sessions = _Session

    hits = repository.search_items_by_vector(
        scope,
        (1.0, 0.0),
        model_id="memory-embed",
        kinds=("profile", "fact"),
        limit=7,
    )

    assert [hit.id for hit in hits] == ["profile"]
    query, params = next((statement, params) for statement, params in calls if "SELECT i.*" in statement)
    assert "CAST(e.embedding AS halfvec)" in query
    assert "ORDER BY CAST(e.embedding AS halfvec) <=>" in query
    assert params["tenant_id"] == 1
    assert params["subject_id"] == "alice"
    assert params["model_id"] == "memory-embed"
    assert params["limit"] == 7
    assert any("embedding IS NULL" in statement for statement, _ in calls)
    assert any("SET embedding = CAST(:literal AS halfvec)" in statement for statement, _ in calls)


def test_active_recall_filters_status_expiry_and_orders_by_importance(repository):
    items = repository.list_active_by_kinds(
        MemoryScope(1, "alice"), ["fact", "preference"]
    )
    assert [item.id for item in items] == ["pref", "explicit"]
    assert repository.list_active_by_kinds(MemoryScope(1, "alice"), []) == []
    assert len(repository.list_active_by_kinds(MemoryScope(1, "alice"), ["fact"], 1)) == 1


def test_touch_used_updates_only_items_in_the_authenticated_memory_scope(repository):
    scope = MemoryScope(1, "alice")
    repository.touch_used(scope, ["profile", "pref", "profile", "missing"])

    items, _ = repository.list_items(scope, limit=20)
    by_id = {item.id: item for item in items}
    other_tenant, _ = repository.list_items(MemoryScope(2, "alice"), limit=20)

    assert by_id["profile"].use_count == 1
    assert by_id["pref"].use_count == 1
    assert by_id["profile"].last_used_at is not None
    assert next(item for item in other_tenant if item.id == "other-tenant").use_count == 0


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


def test_confirm_pending_supersedes_old_lineage_and_is_idempotent(repository):
    scope = MemoryScope(1, "alice")
    old = repository.save_item(
        scope, MemoryItem("", 1, "alice", "fact", "uses MySQL", normalized_key="db")
    )
    pending = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "uses PostgreSQL", normalized_key="db",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=old.id,
    )

    repository.confirm_pending_item(scope, pending.id)
    repository.confirm_pending_item(scope, pending.id)
    rows, _ = repository.list_items(scope)
    statuses = {row.id: row.status for row in rows}
    assert statuses[old.id] == MEMORY_STATUS_SUPERSEDED
    assert statuses[pending.id] == MEMORY_STATUS_ACTIVE


def test_confirm_pending_rejects_expired_and_non_pending_rows(repository):
    scope = MemoryScope(1, "alice")
    with pytest.raises(MemoryConflictError, match="no longer confirmable"):
        repository.confirm_pending_item(scope, "old")

    expired = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "expired proposal", normalized_key="expired-proposal",
            status=MEMORY_STATUS_PENDING, expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        ),
    )
    with pytest.raises(MemoryConflictError, match="no longer confirmable"):
        repository.confirm_pending_item(scope, expired.id)


def test_reject_pending_is_atomic_for_tombstone_embedding_and_dependents(repository):
    scope = MemoryScope(1, "alice")
    proposal = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "forget this proposal", topic="topic", normalized_key="reject",
            status=MEMORY_STATUS_PENDING, source_message_id="source-rejected",
        ),
    )
    dependent = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "dependent proposal", normalized_key="dependent",
            status=MEMORY_STATUS_PENDING,
        ),
    )
    dependent_values = _item(
        dependent.id, "fact", "dependent proposal", "extracted", 3, datetime.now(timezone.utc),
        status=MEMORY_STATUS_PENDING,
    )
    dependent_values["replaces_id"] = proposal.id
    with repository._sessions.begin() as session:
        session.execute(update(memory_items).where(memory_items.c.id == dependent.id).values(**dependent_values))
    with repository._sessions.begin() as session:
        session.execute(
            insert(memory_item_embeddings).values(
                item_id=proposal.id,
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                model_id="embed-v1",
                dims=2,
                vector=b"\x00\x00\x80?\x00\x00\x00@",
            )
        )
        session.connection().exec_driver_sql(
            "CREATE TRIGGER fail_rejection BEFORE DELETE ON memory_items "
            "BEGIN SELECT RAISE(ABORT, 'rejection failure'); END"
        )

    with pytest.raises(IntegrityError, match="rejection failure"):
        repository.reject_pending_item(scope, proposal.id)
    assert repository.list_tombstones(scope) == []
    rows, _ = repository.list_items(scope)
    assert {item.id: item.status for item in rows}[dependent.id] == MEMORY_STATUS_PENDING
    with repository._sessions() as session:
        assert session.execute(
            select(memory_item_embeddings.c.item_id).where(
                memory_item_embeddings.c.item_id == proposal.id
            )
        ).first() is not None

    with repository._sessions.begin() as session:
        session.connection().exec_driver_sql("DROP TRIGGER fail_rejection")
    repository.reject_pending_item(scope, proposal.id)
    assert repository.get_subject(scope) is not None
    assert repository.has_tombstone(scope, memory_fingerprint(proposal.content))
    assert repository.has_tombstone_for_message(scope, "source-rejected", timedelta(hours=1))
    assert {item.id: item.status for item in repository.list_items(scope)[0]}[dependent.id] == MEMORY_STATUS_SUPERSEDED
    with repository._sessions() as session:
        assert session.execute(
            select(memory_item_embeddings.c.item_id).where(
                memory_item_embeddings.c.item_id == proposal.id
            )
        ).first() is None


def test_reject_rechecks_pending_status_and_scope_under_subject_lock(repository):
    scope = MemoryScope(1, "alice")
    active = repository.save_item(
        scope, MemoryItem("", 1, "alice", "fact", "already accepted", normalized_key="accepted")
    )
    with pytest.raises(MemoryConflictError, match="only pending"):
        repository.reject_pending_item(scope, active.id)
    with pytest.raises(MemoryItemNotFoundError):
        repository.reject_pending_item(MemoryScope(2, "alice"), active.id)


def test_edit_invalidates_vector_and_dependent_proposal_and_delete_removes_vector(repository):
    scope = MemoryScope(1, "alice")
    active = repository.save_item(
        scope, MemoryItem("", 1, "alice", "fact", "old wording", normalized_key="edit")
    )
    pending = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "proposal", normalized_key="edit-proposal",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=active.id,
    )
    with repository._sessions.begin() as session:
        session.execute(
            insert(memory_item_embeddings).values(
                item_id=active.id,
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                model_id="embed-v1",
                dims=2,
                vector=b"\x00\x00\x80?\x00\x00\x00@",
            )
        )
    repository.update_item_content(
        scope, active.id, content="new wording", normalized_key="edited", importance=5
    )
    rows, _ = repository.list_items(scope)
    assert {item.id: item.status for item in rows}[pending.id] == MEMORY_STATUS_SUPERSEDED
    assert next(item for item in rows if item.id == active.id).content == "new wording"
    with repository._sessions() as session:
        assert session.execute(
            select(memory_item_embeddings.c.item_id).where(
                memory_item_embeddings.c.item_id == active.id
            )
        ).first() is None

    child = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "child proposal", normalized_key="child",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=active.id,
    )
    with repository._sessions.begin() as session:
        session.execute(
            insert(memory_item_embeddings).values(
                item_id=active.id,
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                model_id="embed-v2",
                dims=2,
                vector=b"\x00\x00\x80?\x00\x00\x00@",
            )
        )
    repository.delete_item(scope, active.id)
    remaining, _ = repository.list_items(scope)
    assert active.id not in {item.id for item in remaining}
    assert {item.id: item.status for item in remaining}[child.id] == MEMORY_STATUS_SUPERSEDED
    with repository._sessions() as session:
        assert session.execute(
            select(memory_item_embeddings.c.item_id).where(
                memory_item_embeddings.c.item_id == active.id
            )
        ).first() is None


def test_supersede_item_marks_active_target_and_pending_dependents(repository):
    scope = MemoryScope(1, "alice")
    active = repository.save_item(
        scope, MemoryItem("", 1, "alice", "fact", "old value", normalized_key="old")
    )
    dependent = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "fact", "proposal", normalized_key="proposal",
            status=MEMORY_STATUS_PENDING,
        ),
        replaces_id=active.id,
    )
    repository.supersede_item(scope, active.id, "new-item-id")
    rows, _ = repository.list_items(scope)
    status = {item.id: item for item in rows}
    assert status[active.id].status == MEMORY_STATUS_SUPERSEDED
    assert status[active.id].superseded_by == "new-item-id"
    assert status[dependent.id].status == MEMORY_STATUS_SUPERSEDED
    assert status[dependent.id].superseded_by == "new-item-id"


def test_expire_overdue_archives_only_expired_active_items(repository):
    scope = MemoryScope(1, "expiry-user")
    repository.ensure_subject(scope)
    expired = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "task", "expired task", normalized_key="expired",
            expires_at=datetime.now(timezone.utc) - timedelta(seconds=1),
        ),
    )
    current = repository.save_item(
        scope,
        MemoryItem(
            "", 1, "alice", "task", "current task", normalized_key="current",
            expires_at=datetime.now(timezone.utc) + timedelta(days=1),
        ),
    )

    assert repository.expire_overdue(scope) == 1

    items, _ = repository.list_items(scope)
    statuses = {item.id: item.status for item in items}
    assert statuses[expired.id] == MEMORY_STATUS_ARCHIVED
    assert statuses[current.id] == MEMORY_STATUS_ACTIVE


def test_tombstone_store_keeps_only_the_newest_bounded_set(repository):
    scope = MemoryScope(1, "alice")
    start = datetime.now(timezone.utc) - timedelta(days=2)
    with repository._sessions.begin() as session:
        session.execute(
            insert(memory_tombstones),
            [
                {
                    "id": f"tombstone-{index}",
                    "tenant_id": scope.tenant_id,
                    "subject_id": scope.subject_id,
                    "topic": "",
                    "fingerprint": f"fingerprint-{index}",
                    "source_message_id": None,
                    "created_at": start + timedelta(seconds=index),
                }
                for index in range(501)
            ],
        )
    repository.add_tombstone(
        scope, topic="", fingerprint="newest-fingerprint", source_message_id=""
    )
    rows = repository.list_tombstones(scope)
    assert len(rows) == 500
    fingerprints = {row.fingerprint for row in rows}
    assert "newest-fingerprint" in fingerprints
    assert "fingerprint-0" not in fingerprints


def test_extraction_enqueue_claim_revision_and_checkpoint_are_durable(repository):
    scope = MemoryScope(1, "alice")
    with repository._sessions.begin() as session:
        session.execute(
            update(memory_subjects)
            .where(memory_subjects.c.tenant_id == 1, memory_subjects.c.subject_id == "alice")
            .values(
                extraction_state={"generation": "g1", "lease_id": "", "lease_until": None},
                pending_sessions=["legacy-session"],
                extract_scheduled_at=None,
            )
        )

    before, scheduled = repository.enqueue_pending_session(scope, "chat-1", timedelta(minutes=1))
    assert before.pending_sessions == ("legacy-session",)
    assert scheduled is True
    _, scheduled_again = repository.enqueue_pending_session(scope, "chat-1", timedelta(minutes=1))
    assert scheduled_again is False

    batch = repository.claim_pending_sessions(scope, "", "worker-1", timedelta(minutes=1))
    assert batch is not None
    assert {item.session_id for item in batch.sessions} == {"chat-1", "legacy-session"}
    chat = next(item for item in batch.sessions if item.session_id == "chat-1")
    assert chat.revision == 2
    assert repository.claim_pending_sessions(scope, "", "worker-2", timedelta(minutes=1)).retry_at

    repository.checkpoint_extraction(
        scope,
        "worker-1",
        chat,
        MemoryMessageCursor(datetime.now(timezone.utc), "message-z"),
        drained=True,
    )
    with repository._sessions() as session:
        progress = session.execute(
            select(memory_extraction_sessions).where(
                memory_extraction_sessions.c.tenant_id == 1,
                memory_extraction_sessions.c.subject_id == "alice",
                memory_extraction_sessions.c.session_id == "chat-1",
            )
        ).mappings().one()
    assert progress["pending"] is False
    assert progress["cursor_id"] == "message-z"


def test_extraction_failure_budget_and_lease_lifecycle(repository):
    scope = MemoryScope(1, "alice")
    with repository._sessions.begin() as session:
        session.execute(
            update(memory_subjects)
            .where(memory_subjects.c.tenant_id == 1, memory_subjects.c.subject_id == "alice")
            .values(
                extraction_state={"generation": "g1", "lease_id": "", "lease_until": None},
                pending_sessions=[],
                extract_scheduled_at=None,
            )
        )
    repository.enqueue_pending_session(scope, "chat-2", timedelta(minutes=1))
    batch = repository.claim_pending_sessions(scope, "", "worker", timedelta(minutes=1))
    assert batch is not None
    extraction = batch.sessions[0]
    failure = MemoryExtractionFailure(
        extraction,
        MemoryMessageCursor(datetime.now(timezone.utc), "message-end"),
        "invalid_json",
    )
    assert repository.record_extraction_failure(scope, "worker", failure) is False
    assert repository.record_extraction_failure(scope, "worker", failure) is False
    assert repository.record_extraction_failure(scope, "worker", failure) is True
    repository.finish_extraction(scope, "worker")
    with pytest.raises(MemoryExtractionLeaseLostError):
        repository.checkpoint_extraction(scope, "worker", extraction, extraction.cursor, True)


def test_apply_extraction_decisions_adds_safe_notes_and_queues_inferences(repository):
    scope = MemoryScope(1, "alice")
    at = datetime.now(timezone.utc)
    segment = TranscriptSegment(
        "chat",
        (
            TranscriptLine("chat", "message-1", at, "works in medical imaging"),
            TranscriptLine("chat", "message-2", at, "asked about shift approvals"),
        ),
        (),
        at,
        "message-2",
    )
    changed = []

    applied = apply_extraction_decisions(
        repository,
        scope,
        segment,
        [],
        [
            MemoryExtractionDecision(action="none"),
            MemoryExtractionDecision(action="update", target=99, topic="missing", content="skip"),
            MemoryExtractionDecision(
                action="add",
                kind="profile",
                topic="role",
                content="works in medical imaging",
                importance=8,
                source=1,
            ),
            MemoryExtractionDecision(
                action="add",
                kind="profile",
                topic="possible role",
                content="may organize shift approvals",
                importance=0,
                source=2,
                inferred=True,
            ),
            MemoryExtractionDecision(
                action="add",
                kind="fact",
                topic="secret",
                content="sk-abcdefghijklmnop0123456789ABCDEF",
            ),
        ],
        after_change=lambda changed_scope: changed.append(changed_scope.subject_id),
    )

    rows, _ = repository.list_items(scope)
    by_topic = {item.topic: item for item in rows}
    assert applied == 2
    assert by_topic["role"].content == "works in medical imaging"
    assert by_topic["role"].importance == 5
    assert by_topic["role"].source_message_id == "message-1"
    assert by_topic["possible role"].status == MEMORY_STATUS_PENDING
    assert by_topic["possible role"].importance == 1
    assert "secret" not in by_topic
    assert changed == ["alice", "alice"]


def test_apply_extraction_decisions_updates_and_deletes_by_scoped_target(repository):
    scope = MemoryScope(1, "alice")
    original = repository.save_item(
        scope,
        MemoryItem("", 1, "alice", "fact", "uses MySQL", topic="database", normalized_key="database"),
    )
    another = repository.save_item(
        scope,
        MemoryItem("", 1, "alice", "fact", "works in Europe", topic="location", normalized_key="location"),
    )
    segment = TranscriptSegment(
        "chat",
        (TranscriptLine("chat", "message-update", datetime.now(timezone.utc), "uses PostgreSQL"),),
        (),
        None,
        "",
    )
    existing = [original, another]

    applied = apply_extraction_decisions(
        repository,
        scope,
        segment,
        existing,
        [
            MemoryExtractionDecision(
                action="update", target=0, kind="fact", topic="wrong model label",
                content="uses PostgreSQL", source=1,
            ),
            MemoryExtractionDecision(
                action="delete", target=1, kind="fact", topic="location", content="",
            ),
        ],
        after_change=lambda _scope: None,
    )

    rows, _ = repository.list_items(scope)
    assert applied == 2
    assert next(item for item in rows if item.id == original.id).status == MEMORY_STATUS_SUPERSEDED
    assert next(item for item in rows if item.id == another.id).status == MEMORY_STATUS_SUPERSEDED
    replacement = next(item for item in rows if item.id != original.id)
    assert replacement.topic == "database"
    assert replacement.content == "uses PostgreSQL"
    assert replacement.source_message_id == "message-update"


def test_apply_extraction_decisions_does_not_restore_a_forgotten_statement(repository):
    scope = MemoryScope(1, "alice")
    content = "never store the private access phrase"
    repository.add_tombstone(
        scope,
        topic="private phrase",
        fingerprint=memory_fingerprint(content),
    )
    segment = TranscriptSegment(
        "chat",
        (TranscriptLine("chat", "message-forgotten", datetime.now(timezone.utc), content),),
        (),
        None,
        "",
    )

    applied = apply_extraction_decisions(
        repository,
        scope,
        segment,
        [],
        [MemoryExtractionDecision(action="add", kind="fact", topic="private phrase", content=content)],
        after_change=lambda _scope: None,
    )

    assert applied == 0
    assert not any(item.content == content for item in repository.list_items(scope)[0])


def test_topic_stats_count_aliases_and_stay_inside_tenant_scope(repository):
    scope = MemoryScope(1, "alice")
    key = normalize_topic_key("门店排班管理")
    first = repository.bump_topic(scope, "门店排班管理", key, "")
    second = repository.bump_topic(scope, "门店排班管理", key, "店员班次安排")

    assert first is not None and first.hits == 1
    assert second is not None and second.hits == 2
    assert second.topic == "门店排班管理"
    assert second.aliases == ("店员班次安排",)
    assert repository.topic_by_key(scope, key).id == first.id
    assert repository.top_topics(MemoryScope(2, "alice")) == []


def test_topic_stats_rename_preserves_aliases_and_promotion_listing(repository):
    scope = MemoryScope(1, "alice")
    original_key = normalize_topic_key("PostgreSQL 连接池问题")
    stat = repository.bump_topic(scope, "PostgreSQL 连接池问题", original_key, "连接池调优")
    assert stat is not None

    new_key = normalize_topic_key("PostgreSQL 连接池配置")
    assert repository.rename_topic(scope, original_key, new_key, "PostgreSQL 连接池配置")
    renamed = repository.topic_by_id(scope, stat.id)
    assert renamed is not None
    assert renamed.normalized_key == new_key
    assert renamed.topic == "PostgreSQL 连接池配置"
    assert renamed.aliases == ("连接池调优", "PostgreSQL 连接池问题")

    other = repository.bump_topic(scope, "数据库迁移", "数据库迁移")
    assert other is not None
    assert not repository.rename_topic(scope, renamed.normalized_key, other.normalized_key, "collision")
    before, total = repository.list_unpromoted_topics(scope)
    assert total == 2
    repository.mark_topic_promoted(scope, renamed.normalized_key)
    remaining, total = repository.list_unpromoted_topics(scope)
    assert total == 1
    assert [item.id for item in remaining] == [other.id]
    repository.delete_topic(scope, other.id)
    assert repository.topic_by_id(scope, other.id) is None
    with repository._sessions() as session:
        assert session.execute(
            select(memory_topic_stats.c.id).where(memory_topic_stats.c.id == other.id)
        ).first() is None
