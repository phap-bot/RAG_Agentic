from datetime import datetime, timezone

from rag_agentic.application.memory_topic_resolution import (
    match_topic_exact,
    match_topic_loose,
    observe_question_topics,
    resolve_topic_surfaces,
)
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.memory import MemoryScope, MemoryTopicStat, normalize_topic_key


class _TopicModel:
    def __init__(self, response: str):
        self.response = response
        self.calls = []

    def chat(self, messages, options):
        self.calls.append((messages, options))
        return ChatResponse(content=self.response)


def _topic(topic, *, aliases=(), hits=1, promoted_at=None):
    now = datetime.now(timezone.utc)
    return MemoryTopicStat(
        id=topic,
        tenant_id=1,
        subject_id="alice",
        normalized_key=normalize_topic_key(topic),
        topic=topic,
        aliases=tuple(aliases),
        hits=hits,
        last_seen_at=now,
        promoted_at=promoted_at,
        created_at=now,
        updated_at=now,
    )


def test_topic_resolution_uses_exact_alias_then_conservative_fuzzy_matching():
    existing = [_topic("门店排班管理", aliases=("店员班次安排",))]
    assert match_topic_exact("门店的排班管理", existing) is existing[0]
    assert match_topic_exact("店员的班次安排", existing) is existing[0]
    assert match_topic_loose("连锁门店排班管理", existing) is existing[0]
    assert match_topic_loose("店员班次安排", existing) is None
    assert match_topic_loose("PostgreSQL 备份恢复", existing) is None


def test_topic_adjudication_batches_unresolved_labels_and_guards_renames():
    existing = [_topic("CI 流水线")]
    model = _TopicModel(
        '{"resolutions":[{"index":0,"same_as":0,"label":"持续集成流水线"},'
        '{"index":1,"same_as":77,"label":"系统"}]}'
    )

    results = resolve_topic_surfaces(["持续集成流水线", "PostgreSQL 备份恢复"], existing, model)

    assert results[0].canonical is existing[0]
    assert results[0].tier == "model"
    assert results[0].merged_label == "持续集成流水线"
    assert results[1].canonical is None
    assert len(model.calls) == 1
    assert model.calls[0][1].max_completion_tokens == 800
    assert model.calls[0][1].thinking is False


def test_malformed_adjudication_entry_discards_the_complete_response():
    existing = [_topic("门店排班管理")]
    model = _TopicModel(
        '{"resolutions":[{"index":0,"same_as":0},'
        '{"index":"bad","same_as":0}]}'
    )

    results = resolve_topic_surfaces(["店员班次安排"], existing, model)

    assert results[0].canonical is None


def test_topic_resolution_collapse_only_new_equivalent_labels_in_one_batch():
    existing = [_topic("门店排班管理")]
    results = resolve_topic_surfaces(
        ["全新研究方向", "全新的研究方向", "门店排班管理"], existing
    )
    assert results[0].canonical is None
    assert results[1].canonical is None
    assert results[1].surface == results[0].surface
    assert results[2].canonical is existing[0]


def test_topic_observation_promotes_repeated_resolved_wordings_once():
    # Use the canonical SQLite test fixture setup locally to verify persistence
    # and the promotion callback as one application boundary.
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from rag_agentic.application.repository.memory import MemoryRepository, metadata

    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(engine)
    repository = MemoryRepository(sessions)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    writes = []
    invalidations = []
    renames = []
    callbacks = {
        "write_interest": lambda current_scope, label: writes.append((current_scope, label)),
        "rename_interest": lambda current_scope, old, new: renames.append((old, new)),
        "invalidate_interest": lambda current_scope, label: invalidations.append(label),
    }

    assert observe_question_topics(
        repository, scope, ["门店排班管理"], model=None, interest_threshold=3, **callbacks
    ) == []
    assert observe_question_topics(
        repository, scope, ["门店的排班管理"], model=None, interest_threshold=3, **callbacks
    ) == []
    assert observe_question_topics(
        repository,
        scope,
        ["连锁门店排班管理"],
        model=None,
        interest_threshold=3,
        **callbacks,
    ) == ["门店排班管理"]
    assert [stat.hits for stat in repository.top_topics(scope)] == [3]
    assert writes == [(scope, "门店排班管理")]
    assert invalidations == ["门店排班管理"]
    assert not renames

    # The topic has been promoted, so the same recurrence cannot create another
    # interest item through this callback.
    assert observe_question_topics(
        repository, scope, ["门店排班管理"], model=None, interest_threshold=3, **callbacks
    ) == []
    assert len(writes) == 1
    engine.dispose()


def test_topic_observation_uses_and_remembers_model_synonym_resolution():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from rag_agentic.application.repository.memory import MemoryRepository, metadata

    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MemoryRepository(sessionmaker(engine))
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    model = _TopicModel('{"resolutions":[{"index":0,"same_as":0,"label":null}]}')
    writes = []
    callbacks = {
        "write_interest": lambda current_scope, label: writes.append(label),
        "rename_interest": lambda *_args: None,
        "invalidate_interest": lambda *_args: None,
    }
    observe_question_topics(repository, scope, ["门店排班管理"], model=None, interest_threshold=3, **callbacks)
    observe_question_topics(repository, scope, ["店员班次安排"], model=model, interest_threshold=3, **callbacks)
    calls_after_resolution = len(model.calls)
    promoted = observe_question_topics(
        repository, scope, ["店员班次安排"], model=model, interest_threshold=3, **callbacks
    )

    assert calls_after_resolution == 1
    assert len(model.calls) == calls_after_resolution
    assert promoted == ["门店排班管理"]
    assert repository.top_topics(scope)[0].aliases == ("店员班次安排",)
    assert writes == ["门店排班管理"]
    engine.dispose()
