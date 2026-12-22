"""Register the long-term memory extraction task on the Python executor."""

from __future__ import annotations

from datetime import timedelta
import json
from typing import Mapping

from opentelemetry import context as otel_context

from rag_agentic.application.memory_extraction_worker import (
    MemoryExtractionPayload,
    MemoryExtractionWorker,
)
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent
from rag_agentic.tracing.langfuse import traceparent_from_context

TYPE_MEMORY_EXTRACT = "memory:extract"
QUEUE_MEMORY = "memory"
MEMORY_EXTRACT_TIMEOUT_SECONDS = timedelta(minutes=9).total_seconds()
MEMORY_EXTRACT_MAX_RETRIES = 2


def register_memory_extraction_task(
    executor: SyncTaskExecutor,
    worker: MemoryExtractionWorker,
) -> None:
    """Bind executor retry/deadline state, tracing, and cancellation to the worker."""

    def handle(context: TaskExecutionContext, task: Task) -> None:
        payload = _decode_payload(task.payload)
        trace_context = attach_traceparent(
            otel_context.get_current(), _traceparent(payload)
        )
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            worker.handle(payload, cancellation_event=context.cancellation_event)
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_MEMORY_EXTRACT, handle)


def memory_extraction_task(
    payload: MemoryExtractionPayload | Mapping[str, object],
    *,
    delay: timedelta = timedelta(0),
    task_id: str | None = None,
) -> Task:
    if isinstance(payload, MemoryExtractionPayload):
        value: dict[str, object] = {
            "tenant_id": payload.tenant_id,
            "subject_id": payload.subject_id,
            "session_id": payload.session_id,
            "message_id": payload.message_id,
            "chat_model_id": payload.chat_model_id,
            "language": payload.language,
            "lf_traceparent": payload.lf_traceparent,
        }
    else:
        value = dict(payload)
    if not value.get("lf_traceparent"):
        traceparent = traceparent_from_context(otel_context.get_current())
        if traceparent:
            value["lf_traceparent"] = traceparent
    if not value.get("lf_traceparent"):
        value.pop("lf_traceparent", None)
    return Task(
        type=TYPE_MEMORY_EXTRACT,
        payload=json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(),
        options=TaskOptions(
            task_id=task_id,
            queue=QUEUE_MEMORY,
            process_in_seconds=max(delay.total_seconds(), 0),
            max_retry=MEMORY_EXTRACT_MAX_RETRIES,
            timeout_seconds=MEMORY_EXTRACT_TIMEOUT_SECONDS,
        ),
    )


def _decode_payload(payload: bytes) -> dict[str, object]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError("invalid memory extraction task payload") from error
    if not isinstance(value, dict):
        raise ValueError("memory extraction task payload must be an object")
    return value


def _traceparent(payload: Mapping[str, object]) -> str:
    value = payload.get("lf_traceparent", "")
    return value if isinstance(value, str) else ""


__all__ = [
    "MEMORY_EXTRACT_MAX_RETRIES",
    "MEMORY_EXTRACT_TIMEOUT_SECONDS",
    "QUEUE_MEMORY",
    "TYPE_MEMORY_EXTRACT",
    "memory_extraction_task",
    "register_memory_extraction_task",
]
