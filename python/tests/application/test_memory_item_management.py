from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_item_management import MemoryItemManager, MemoryItemWriteError
from rag_agentic.application.repository.memory import (
    MemoryConflictError,
    MemoryItemNotFoundError,
    MemoryRepository,
    metadata,
)
from rag_agentic.models.memory import (
    MEMORY_ORIGIN_MANUAL,
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_PENDING,
    MemoryItem,
    MemoryScope,
    memory_fingerprint,
    normalize_topic_key,
)
from rag_agentic.application.repository.memory import memory_doc_affinity, memory_items


class _EmbeddingStore:
    def __init__(self):
        self.items = []

    def store(self, scope, config, item):
        self.items.append((scope, config.enabled, item.id))
        return True


def _manager(*, config=None):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MemoryRepository(sessionmaker(engine))
    active_config = config or MemoryExtractionConfig(enabled=True, max_items=2)
    changes = []
    embeddings = _EmbeddingStore()
    manager = MemoryItemManager(
        repository,
        lambda _tenant_id: active_config,
        after_change=changes.append,
        embedding_store=embeddings,
    )
    return engine, repository, manager, changes, embeddings


def test_create_item_sanitizes_redacts_deduplicates_and_enforces_capacity():
    engine, repository, manager, changes, embeddings = _manager()
    scope = MemoryScope(1, "alice")
    try:
        first = manager.create_item(
            scope, "invalid-kind", "Uses PostgreSQL\napi_key=secret-value", 2
        )
        assert first.kind == "fact"
        assert first.origin == MEMORY_ORIGIN_MANUAL
        assert first.status == MEMORY_STATUS_ACTIVE
        assert "secret-value" not in first.content

        replay = manager.create_item(scope, "fact", first.content, 5)
        assert replay.id == first.id
        assert len(changes) == 1

        second = manager.create_item(scope, "preference", "Prefers concise answers", 5)
        third = manager.create_item(scope, "interest", "Studies graph databases", 4)
        assert repository.count_active(scope) == 2
        assert repository.get_item(scope, first.id).status == MEMORY_STATUS_ARCHIVED
        assert repository.get_item(scope, second.id).status == MEMORY_STATUS_ACTIVE
        assert repository.get_item(scope, third.id).status == MEMORY_STATUS_ACTIVE
        assert len(embeddings.items) == 3
    finally:
        engine.dispose()


def test_update_item_keeps_scope_and_marks_user_edits_manual():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        item = manager.create_item(scope, "fact", "Uses Python", 3)
        updated = manager.update_item(scope, item.id, "Now uses Python 3.13", 99)

        assert updated.content == "Now uses Python 3.13"
        assert updated.importance == 5
        assert updated.origin == MEMORY_ORIGIN_MANUAL
        assert repository.get_item(scope, item.id).content == updated.content
        assert len(changes) == 2
        assert repository.get_item(MemoryScope(2, "alice"), item.id) is None
    finally:
        engine.dispose()


def test_manual_write_rejects_empty_or_forgotten_content():
    engine, repository, manager, _, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        for content in ("\n\t", "api_key=very-long-secret-value"):
            try:
                manager.create_item(scope, "fact", content, 3)
            except MemoryItemWriteError:
                pass
            else:
                raise AssertionError("unsafe or empty memory content was accepted")

        repository.ensure_subject(scope)
        repository.add_tombstone(
            scope,
            topic="",
            fingerprint=memory_fingerprint("Previously deleted fact"),
        )
        try:
            manager.create_item(scope, "fact", "Previously deleted fact", 3)
        except MemoryItemWriteError as error:
            assert "forgotten" in str(error)
        else:
            raise AssertionError("a tombstoned memory was recreated")
    finally:
        engine.dispose()


def test_confirm_promotes_pending_item_and_supersedes_its_active_predecessor():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        repository.ensure_subject(scope)
        previous = repository.save_item(
            scope,
            MemoryItem(
                id="",
                tenant_id=1,
                subject_id="alice",
                kind="profile",
                topic="database",
                normalized_key="database",
                content="Uses MySQL",
                importance=3,
                status=MEMORY_STATUS_ACTIVE,
            ),
        )
        proposal = repository.save_item(
            scope,
            MemoryItem(
                id="",
                tenant_id=1,
                subject_id="alice",
                kind="profile",
                topic="database",
                normalized_key="database",
                content="Uses PostgreSQL",
                importance=4,
                status=MEMORY_STATUS_PENDING,
                replaces_id=previous.id,
            ),
        )

        confirmed = manager.confirm_item(scope, proposal.id)

        assert confirmed.status == MEMORY_STATUS_ACTIVE
        assert repository.get_item(scope, previous.id).superseded_by == proposal.id
        assert len(changes) == 1
        assert manager.confirm_item(scope, proposal.id).id == proposal.id
    finally:
        engine.dispose()


def test_reject_pending_tombstones_atomically_and_rejects_active_items():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        repository.ensure_subject(scope)
        pending = repository.save_item(
            scope,
            MemoryItem(
                id="",
                tenant_id=1,
                subject_id="alice",
                kind="fact",
                content="Will relocate to Toronto",
                normalized_key="relocation",
                status=MEMORY_STATUS_PENDING,
                source_message_id="source-1",
            ),
        )
        manager.reject_item(scope, pending.id)
        assert repository.get_item(scope, pending.id) is None
        assert repository.has_tombstone(scope, memory_fingerprint(pending.content))
        assert len(changes) == 1

        active = manager.create_item(scope, "fact", "Uses Python", 3)
        try:
            manager.reject_item(scope, active.id)
        except MemoryConflictError:
            pass
        else:
            raise AssertionError("an active item was accepted as a pending rejection")
    finally:
        engine.dispose()


def test_delete_tombstones_and_removes_item_without_cross_scope_access():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        item = manager.create_item(scope, "fact", "Uses Python", 3)
        manager.delete_item(scope, item.id)

        assert repository.get_item(scope, item.id) is None
        assert repository.has_tombstone(scope, memory_fingerprint(item.content))
        assert len(changes) == 2
        try:
            manager.delete_item(MemoryScope(2, "alice"), item.id)
        except MemoryItemNotFoundError:
            pass
        else:
            raise AssertionError("a different tenant accessed the deleted item")
    finally:
        engine.dispose()


def test_clear_tombstones_all_statuses_and_deletes_topics_and_doc_affinity():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    now = datetime.now(timezone.utc)
    try:
        repository.ensure_subject(scope)
        records = []
        for status in (
            MEMORY_STATUS_ACTIVE,
            MEMORY_STATUS_PENDING,
            MEMORY_STATUS_ARCHIVED,
            "superseded",
        ):
            records.append(
                repository.save_item(
                    scope,
                    MemoryItem(
                        id="",
                        tenant_id=1,
                        subject_id="alice",
                        kind="fact",
                        content=f"Memory status {status}",
                        topic="status",
                        normalized_key=f"status-{status}",
                        status=status,
                        source_message_id=f"source-{status}",
                        valid_from=now,
                    ),
                )
            )
        repository.bump_topic(scope, "Python", "python")
        with repository._sessions.begin() as session:
            session.execute(
                insert(memory_doc_affinity).values(
                    id="doc-affinity",
                    tenant_id=1,
                    subject_id="alice",
                    knowledge_id="knowledge-1",
                    knowledge_base_id="kb-1",
                    title="Python guide",
                    hits=3,
                    last_used_at=now,
                    created_at=now,
                    updated_at=now,
                )
            )

        removed = manager.clear(scope)

        assert removed == 4
        assert repository.list_items(scope)[1] == 0
        assert repository.list_tombstones(scope, limit=10)
        assert repository.list_unpromoted_topics(scope) == ([], 0)
        with repository._sessions() as session:
            assert session.execute(
                memory_doc_affinity.select().where(
                    memory_doc_affinity.c.tenant_id == 1,
                    memory_doc_affinity.c.subject_id == "alice",
                )
            ).first() is None
        assert len(changes) == 1
        assert {item.source_message_id for item in records}.issubset(
            {tombstone.source_message_id for tombstone in repository.list_tombstones(scope)}
        )
    finally:
        engine.dispose()


def test_settings_merge_workspace_user_and_active_count():
    engine, repository, manager, _, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        before = manager.get_settings(scope)
        assert before.workspace_enabled is True
        assert before.user_enabled is True
        assert before.effective is True
        assert before.write_mode == "explicit_only"
        assert before.max_items == 2

        manager.create_item(scope, "fact", "Uses Python", 3)
        after = manager.get_settings(scope)
        assert after.item_count == 1

        manager.set_enabled(scope, False)
        disabled = manager.get_settings(scope)
        assert disabled.workspace_enabled is True
        assert disabled.user_enabled is False
        assert disabled.effective is False
        assert repository.get_subject(scope).enabled is False
    finally:
        engine.dispose()


def test_clear_spends_its_tombstone_budget_on_active_then_pending_items():
    engine, repository, manager, _, _ = _manager()
    scope = MemoryScope(1, "alice")
    now = datetime.now(timezone.utc)
    try:
        repository.ensure_subject(scope)
        records = []
        for index in range(501):
            status = (
                MEMORY_STATUS_ACTIVE
                if index < 200
                else MEMORY_STATUS_PENDING
                if index < 500
                else MEMORY_STATUS_ARCHIVED
            )
            records.append(
                {
                    "id": f"item-{index}",
                    "tenant_id": 1,
                    "subject_id": "alice",
                    "kind": "fact",
                    "content": f"Unique remembered statement number {index}",
                    "topic": "",
                    "normalized_key": f"item-{index}",
                    "importance": 3,
                    "origin": MEMORY_ORIGIN_MANUAL,
                    "status": status,
                    "source_message_id": f"source-{index}",
                    "valid_from": now,
                    "created_at": now,
                    "updated_at": now,
                }
            )
        with repository._sessions.begin() as session:
            session.execute(insert(memory_items), records)

        assert manager.clear(scope) == 501
        tombstones = repository.list_tombstones(scope, limit=1000)
        assert len(tombstones) == 500
        assert all(
            tombstone.source_message_id != "source-500" for tombstone in tombstones
        )
    finally:
        engine.dispose()


def test_topics_list_threshold_and_promote_only_once():
    engine, repository, manager, changes, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        repository.ensure_subject(scope)
        stat = repository.bump_topic(scope, "PostgreSQL", normalize_topic_key("PostgreSQL"), "Postgres")
        repository.bump_topic(scope, "PostgreSQL", normalize_topic_key("PostgreSQL"), "Postgres")
        assert stat is not None

        topics, total = manager.list_topics(scope, limit=10, offset=0)
        assert total == 1
        assert topics[0].topic == "PostgreSQL"
        assert topics[0].aliases == ("Postgres",)
        assert topics[0].hits == 2
        assert topics[0].threshold == 3

        promoted = manager.promote_topic(scope, stat.id)
        assert promoted.kind == "interest"
        assert promoted.content == "PostgreSQL"
        assert promoted.topic == "PostgreSQL"
        assert promoted.origin == MEMORY_ORIGIN_MANUAL
        assert manager.list_topics(scope, limit=10, offset=0) == ([], 0)
        assert len(changes) == 1
        try:
            manager.promote_topic(scope, stat.id)
        except LookupError:
            pass
        else:
            raise AssertionError("a promoted topic was promoted twice")
    finally:
        engine.dispose()


def test_delete_topic_tombstones_label_and_alias_before_removing_counter():
    engine, repository, manager, _, _ = _manager()
    scope = MemoryScope(1, "alice")
    try:
        repository.ensure_subject(scope)
        stat = repository.bump_topic(scope, "PostgreSQL", "postgresql", "Postgres")
        assert stat is not None

        manager.delete_topic(scope, stat.id)

        assert repository.topic_by_id(scope, stat.id) is None
        assert repository.has_tombstone(scope, memory_fingerprint("PostgreSQL"))
        assert repository.has_tombstone(scope, memory_fingerprint("Postgres"))
        try:
            manager.delete_topic(scope, stat.id)
        except LookupError:
            pass
        else:
            raise AssertionError("a deleted topic was deleted twice")
    finally:
        engine.dispose()
