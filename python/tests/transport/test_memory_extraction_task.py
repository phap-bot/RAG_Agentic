from datetime import timedelta
from threading import Event

import pytest

from rag_agentic.application.image_task_lifecycle import RetryMetadata
from rag_agentic.application.memory_extraction_worker import MemoryExtractionPayload
from rag_agentic.transport.memory_extraction_task import (
    MEMORY_EXTRACT_MAX_RETRIES,
    MEMORY_EXTRACT_TIMEOUT_SECONDS,
    QUEUE_MEMORY,
    TYPE_MEMORY_EXTRACT,
    memory_extraction_task,
    register_memory_extraction_task,
)
from rag_agentic.transport.sync_task import Task, TaskExecutionContext


class _Executor:
    def __init__(self):
        self.handlers = {}

    def register_handler(self, task_type, handler):
        self.handlers[task_type] = handler


class _Worker:
    def __init__(self):
        self.calls = []

    def handle(self, payload, *, cancellation_event=None):
        self.calls.append((payload, cancellation_event))


def test_memory_extract_task_preserves_go_queue_retry_and_deadline_contract():
    payload = MemoryExtractionPayload(7, "alice", "chat", "message", "model", "vi")

    task = memory_extraction_task(payload, delay=timedelta(seconds=3))

    assert task.type == TYPE_MEMORY_EXTRACT
    assert task.options.queue == QUEUE_MEMORY
    assert task.options.max_retry == MEMORY_EXTRACT_MAX_RETRIES == 2
    assert task.options.timeout_seconds == MEMORY_EXTRACT_TIMEOUT_SECONDS == 540
    assert task.options.process_in_seconds == 3
    assert b'"tenant_id":7' in task.payload
    assert "\"language\":\"vi\"" in task.payload.decode()


def test_memory_extract_task_keeps_traceparent_across_follow_up_enqueue():
    payload = MemoryExtractionPayload(
        7,
        "alice",
        "chat",
        lf_traceparent="00-0123456789abcdef0123456789abcdef-0123456789abcdef-01",
    )

    task = memory_extraction_task(payload)

    assert b'"lf_traceparent":"00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"' in task.payload


def test_memory_extract_task_injects_current_trace_context(monkeypatch):
    traceparent = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"
    monkeypatch.setattr(
        "rag_agentic.transport.memory_extraction_task.traceparent_from_context",
        lambda context: traceparent,
    )

    task = memory_extraction_task(MemoryExtractionPayload(7, "alice", "chat"))

    assert f'"lf_traceparent":"{traceparent}"'.encode() in task.payload


def test_memory_extract_handler_passes_cancellation_and_decoded_payload():
    executor = _Executor()
    worker = _Worker()
    register_memory_extraction_task(executor, worker)
    cancellation = Event()
    context = TaskExecutionContext(cancellation, RetryMetadata(0, 2), None)
    payload = MemoryExtractionPayload(7, "alice", "chat")

    executor.handlers[TYPE_MEMORY_EXTRACT](context, memory_extraction_task(payload))

    assert worker.calls == [
        (
            {
                "tenant_id": 7,
                "subject_id": "alice",
                "session_id": "chat",
                "message_id": "",
                "chat_model_id": "",
                "language": "",
            },
            cancellation,
        )
    ]


@pytest.mark.parametrize("payload", [b"not-json", b"[]"])
def test_memory_extract_handler_rejects_invalid_task_payload(payload):
    executor = _Executor()
    worker = _Worker()
    register_memory_extraction_task(executor, worker)
    context = TaskExecutionContext(Event(), RetryMetadata(0, 2), None)

    with pytest.raises(ValueError, match="memory extraction task payload"):
        executor.handlers[TYPE_MEMORY_EXTRACT](
            context,
            Task(TYPE_MEMORY_EXTRACT, payload),
        )
