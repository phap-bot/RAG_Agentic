from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_item_management import MemoryItemManager, MemoryItemWriteError
from rag_agentic.application.repository.memory import MemoryRepository, metadata
from rag_agentic.models.memory import (
    MEMORY_ORIGIN_MANUAL,
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MemoryScope,
    memory_fingerprint,
)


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
