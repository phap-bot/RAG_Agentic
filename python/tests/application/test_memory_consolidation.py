from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine
from sqlalchemy import update
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.memory_consolidation import MemoryConsolidator
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.repository.memory import MemoryRepository, memory_items, metadata
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.memory import MemoryItem, MemoryScope


class _Model:
    def __init__(self, content):
        self.content = content
        self.calls = []

    def chat(self, messages, options):
        self.calls.append((messages, options))
        return ChatResponse(content=self.content)


def _runtime(model):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MemoryRepository(sessionmaker(engine))
    changed = []
    stored = []
    backfilled = []
    consolidator = MemoryConsolidator(
        repository,
        lambda _tenant_id, _model_id: model,
        after_change=changed.append,
        store_embedding=lambda _scope, _config, item: stored.append(item.id) or True,
        backfill_embeddings=lambda scope, _config, limit: backfilled.append((scope, limit)) or 0,
    )
    return engine, repository, consolidator, changed, stored, backfilled


def _save(repository, scope, *, kind, topic, content, created_at=None):
    item = MemoryItem(
        id="",
        tenant_id=scope.tenant_id,
        subject_id=scope.subject_id,
        kind=kind,
        topic=topic,
        content=content,
        normalized_key=f"{topic}-{content}".replace(" ", "-"),
        importance=4,
        valid_from=created_at,
    )
    return repository.save_item(scope, item)


def test_forced_review_merges_model_approved_same_kind_records_and_runs_backfill():
    model = _Model('{"statement":"Prefers concise direct answers"}')
    engine, repository, consolidator, changed, stored, backfilled = _runtime(model)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    _save(
        repository,
        scope,
        kind="preference",
        topic="answer style",
        content="Prefers concise answers",
    )
    _save(
        repository,
        scope,
        kind="preference",
        topic="answer style",
        content="Wants direct answers",
    )
    config = MemoryExtractionConfig(enabled=True, embedding_model_id="memory-embed")

    result = consolidator.review(scope, config, "chat-model", force=True)

    assert (result.merged, result.reviewed, result.candidates, result.skipped) == (1, 2, 1, "")
    active, total = repository.list_items(scope, status="active")
    superseded, _ = repository.list_items(scope, status="superseded")
    assert total == 1
    assert active[0].content == "Prefers concise direct answers"
    assert len(superseded) == 2
    assert stored == [active[0].id]
    assert changed == [scope]
    assert backfilled == [(scope, 200)]
    assert model.calls[0][1].max_completion_tokens == 600
    assert model.calls[0][1].thinking is False
    engine.dispose()


def test_daily_review_respects_too_few_items_and_forced_rate_limit():
    model = _Model('{"statement":""}')
    engine, repository, consolidator, changed, _stored, backfilled = _runtime(model)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    config = MemoryExtractionConfig(enabled=True)

    daily = consolidator.review(scope, config, "chat-model")
    forced = consolidator.review(scope, config, "chat-model", force=True)
    forced_again = consolidator.review(scope, config, "chat-model", force=True)

    assert daily.skipped == "too_few_items"
    assert forced.skipped == "no_candidates"
    assert forced_again.skipped == "too_soon"
    assert model.calls == []
    assert changed == []
    assert backfilled == [(scope, 200), (scope, 200)]
    engine.dispose()


def test_consolidation_does_not_cluster_different_kinds():
    model = _Model('{"statement":"should not be called"}')
    engine, repository, consolidator, _changed, _stored, _backfilled = _runtime(model)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    _save(repository, scope, kind="fact", topic="role", content="Works on Python")
    _save(repository, scope, kind="preference", topic="role", content="Works on Python")

    result = consolidator.review(
        scope, MemoryExtractionConfig(enabled=True), "chat-model", force=True
    )

    assert result.candidates == 0
    assert result.skipped == "no_candidates"
    assert model.calls == []
    engine.dispose()


def test_review_demotes_stale_tasks_without_deleting_the_record():
    model = _Model('{"statement":""}')
    engine, repository, consolidator, changed, _stored, _backfilled = _runtime(model)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    task = _save(
        repository,
        scope,
        kind="task",
        topic="payment rewrite",
        content="Refactor payment flow",
    )
    old = datetime.now(timezone.utc) - timedelta(days=46)
    with repository._sessions.begin() as session:
        session.execute(
            update(memory_items)
            .where(memory_items.c.id == task.id)
            .values(valid_from=old)
        )

    result = consolidator.review(
        scope, MemoryExtractionConfig(enabled=True), "chat-model", force=True
    )

    active, total = repository.list_items(scope, status="active")
    assert result.demoted == 1
    assert total == 1
    assert active[0].id == task.id
    assert active[0].importance == 1
    assert changed == [scope]
    engine.dispose()
