from datetime import datetime, timedelta, timezone
from threading import Event

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.memory_extraction import InvalidMemoryExtractionOutput
from rag_agentic.application.memory_extraction_worker import (
    ExtractionCancelledError,
    MemoryExtractionConfig,
    MemoryExtractionPayload,
    MemoryExtractionWorker,
)
from rag_agentic.application.repository.memory import (
    MemoryRepository,
    memory_extraction_sessions,
    metadata as memory_metadata,
)
from rag_agentic.application.repository.message import (
    MessageRepository,
    messages,
    metadata as message_metadata,
)
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.memory import MemoryScope


class _Model:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    def chat(self, _messages, _options):
        self.calls += 1
        return ChatResponse(content=self.content)


class _CancellingModel(_Model):
    def __init__(self, content, cancellation):
        super().__init__(content)
        self.cancellation = cancellation

    def chat(self, messages, options):
        response = super().chat(messages, options)
        self.cancellation.set()
        return response


def _runtime(model, schedule_task=None):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    memory_metadata.create_all(engine)
    message_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    repository = MemoryRepository(sessions)
    message_repository = MessageRepository(sessions)
    topic_batches = []
    worker = MemoryExtractionWorker(
        repository,
        message_repository,
        config_for_tenant=lambda _tenant_id: MemoryExtractionConfig(
            enabled=True, write_mode="auto", extract_model_id="extract-model"
        ),
        model_for_id=lambda _tenant_id, _model_id: model,
        after_change=lambda _scope: None,
        observe_topics=lambda _scope, _config, _model, topics: topic_batches.append(tuple(topics)),
        schedule_task=schedule_task,
    )
    return engine, sessions, repository, worker, topic_batches


def _queue_turn(repository, sessions):
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    _, scheduled = repository.enqueue_pending_session(scope, "chat-1", timedelta(minutes=5))
    assert scheduled
    start = datetime(2026, 4, 5, tzinfo=timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(messages),
            [
                {
                    "id": "user-1",
                    "session_id": "chat-1",
                    "role": "user",
                    "content": "I work on medical imaging",
                    "created_at": start,
                },
                {
                    "id": "assistant-1",
                    "session_id": "chat-1",
                    "role": "assistant",
                    "content": "Understood",
                    "created_at": start + timedelta(seconds=1),
                },
            ],
        )
    return scope


def test_worker_extracts_and_checkpoints_user_turn_with_assistant_cursor():
    model = _Model(
        '{"memories":[{"action":"add","kind":"profile","topic":"role",'
        '"content":"Works on medical imaging","source":1}],"topics":["medical imaging"]}'
    )
    engine, sessions, repository, worker, topics = _runtime(model)
    scope = _queue_turn(repository, sessions)

    worker.handle(MemoryExtractionPayload(1, "alice", "chat-1", "assistant-1"))

    items, total = repository.list_items(scope, status="active")
    assert total == 1
    assert items[0].content == "Works on medical imaging"
    assert items[0].source_message_id == "user-1"
    assert topics == [("medical imaging",)]
    with sessions() as session:
        progress = session.execute(
            select(memory_extraction_sessions).where(
                memory_extraction_sessions.c.session_id == "chat-1"
            )
        ).mappings().one()
    assert progress["cursor_id"] == "assistant-1"
    assert progress["pending"] is False
    engine.dispose()


def test_memory_extraction_config_applies_go_defaults_and_bounds():
    config = MemoryExtractionConfig.from_mapping(
        {
            "enabled": True,
            "write_mode": "auto",
            "max_items": 5000,
            "interest_threshold": 50,
            "embedding_model_id": "memory-embed",
            "vector_recall": False,
            "extract_delay_seconds": 1,
            "extract_min_interval_seconds": 0,
            "extract_instructions": "x" * 1001,
        }
    )

    assert config.auto_extract_enabled
    assert config.effective_max_items == 2000
    assert config.effective_interest_threshold == 20
    assert config.embedding_model_id == "memory-embed"
    assert config.vector_recall is False
    assert config.extract_delay == timedelta(seconds=5)
    assert config.extract_min_interval == timedelta(minutes=5)
    assert len(config.extract_instructions) == 1000


def test_worker_retries_invalid_output_and_skips_range_after_third_failure():
    model = _Model("")
    engine, sessions, repository, worker, _topics = _runtime(model)
    scope = _queue_turn(repository, sessions)
    payload = MemoryExtractionPayload(1, "alice", "chat-1", "assistant-1")

    with pytest.raises(InvalidMemoryExtractionOutput):
        worker.handle(payload)
    assert repository.has_pending_extraction(scope)
    with pytest.raises(InvalidMemoryExtractionOutput):
        worker.handle(payload)
    assert repository.has_pending_extraction(scope)

    worker.handle(payload)

    assert not repository.has_pending_extraction(scope)
    assert model.calls == 6  # each invalid pass gets Go's one larger-budget retry
    with sessions() as session:
        progress = session.execute(
            select(memory_extraction_sessions).where(
                memory_extraction_sessions.c.session_id == "chat-1"
            )
        ).mappings().one()
    assert progress["failure_count"] == 3
    assert progress["failed_at"] is not None
    assert progress["cursor_id"] == "assistant-1"
    engine.dispose()


def test_worker_caps_one_run_and_schedules_durable_follow_up():
    model = _Model('{"memories":[],"topics":[]}')
    queued = []
    engine, sessions, repository, worker, _topics = _runtime(
        model, schedule_task=lambda payload, delay: queued.append((payload, delay))
    )
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    _, scheduled = repository.enqueue_pending_session(scope, "chat-1", timedelta(minutes=5))
    assert scheduled
    start = datetime(2026, 4, 5, tzinfo=timezone.utc)
    rows = []
    for index in range(4):
        at = start + timedelta(hours=2 * index)
        rows.extend(
            [
                {
                    "id": f"user-{index}",
                    "session_id": "chat-1",
                    "role": "user",
                    "content": f"question {index}",
                    "created_at": at,
                },
                {
                    "id": f"assistant-{index}",
                    "session_id": "chat-1",
                    "role": "assistant",
                    "content": "answer",
                    "created_at": at + timedelta(seconds=1),
                },
            ]
        )
    with sessions.begin() as session:
        session.execute(insert(messages), rows)

    payload = MemoryExtractionPayload(1, "alice", "chat-1", "assistant-3")
    worker.handle(payload)

    assert model.calls == 3
    assert repository.has_pending_extraction(scope)
    assert queued == [(payload, timedelta(seconds=15))]
    engine.dispose()


def test_worker_clears_scheduled_marker_when_follow_up_enqueue_fails():
    model = _Model('{"memories":[],"topics":[]}')

    def fail_schedule(_payload, _delay):
        raise RuntimeError("queue unavailable")

    engine, sessions, repository, worker, _topics = _runtime(model, schedule_task=fail_schedule)
    scope = MemoryScope(1, "alice")
    repository.ensure_subject(scope)
    _, scheduled = repository.enqueue_pending_session(scope, "chat-1", timedelta(minutes=5))
    assert scheduled
    start = datetime(2026, 4, 5, tzinfo=timezone.utc)
    rows = [
        {
            "id": f"user-{index}",
            "session_id": "chat-1",
            "role": "user",
            "content": f"question {index}",
            "created_at": start + timedelta(hours=2 * index),
        }
        for index in range(4)
    ]
    with sessions.begin() as session:
        session.execute(insert(messages), rows)

    with pytest.raises(RuntimeError, match="queue unavailable"):
        worker.handle(MemoryExtractionPayload(1, "alice", "chat-1"))

    subject = repository.get_subject(scope)
    assert repository.has_pending_extraction(scope)
    assert subject is not None
    assert subject.extract_scheduled_at is None
    engine.dispose()


def test_worker_does_not_apply_or_checkpoint_after_executor_deadline():
    cancellation = Event()
    model = _CancellingModel(
        '{"memories":[{"action":"add","kind":"profile","topic":"role",'
        '"content":"Works on medical imaging","source":1}],"topics":[]}',
        cancellation,
    )
    engine, sessions, repository, worker, _topics = _runtime(model)
    scope = _queue_turn(repository, sessions)

    with pytest.raises(ExtractionCancelledError):
        worker.handle(
            MemoryExtractionPayload(1, "alice", "chat-1", "assistant-1"),
            cancellation_event=cancellation,
        )

    assert repository.list_items(scope)[1] == 0
    assert repository.has_pending_extraction(scope)
    subject = repository.get_subject(scope)
    assert subject is not None
    assert subject.extraction_state.lease_id == ""
    engine.dispose()
