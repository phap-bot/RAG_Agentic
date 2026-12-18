"""Register permanent document processing with the Python task executor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_process_worker import (
    DocumentProcessDependencies,
    handle_document_process_task,
)
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent

TYPE_DOCUMENT_PROCESS = "document:process"
QUEUE_DOCUMENT_PROCESS = "default"
DOCUMENT_PROCESS_TIMEOUT_SECONDS = timedelta(hours=2).total_seconds()
DOCUMENT_PROCESS_MAX_RETRIES = 3


@dataclass(frozen=True, slots=True)
class DocumentProcessTaskDependencies:
    application: DocumentProcessDependencies


def register_document_process_task(
    executor: SyncTaskExecutor,
    dependencies: DocumentProcessTaskDependencies,
) -> None:
    """Connect executor retry/deadline state to the application worker."""

    def handle(context: TaskExecutionContext, task: Task) -> None:
        traceparent = _traceparent(task.payload)
        trace_context = attach_traceparent(otel_context.get_current(), traceparent)
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            handle_document_process_task(
                task.payload,
                retry=context.retry,
                cancellation_event=context.cancellation_event,
                dependencies=dependencies.application,
            )
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_DOCUMENT_PROCESS, handle)


def document_process_task(payload: bytes, *, task_id: str | None = None) -> Task:
    """Build the Go-compatible default-queue task envelope."""
    return Task(
        type=TYPE_DOCUMENT_PROCESS,
        payload=payload,
        options=TaskOptions(
            task_id=task_id,
            queue=QUEUE_DOCUMENT_PROCESS,
            max_retry=DOCUMENT_PROCESS_MAX_RETRIES,
            timeout_seconds=DOCUMENT_PROCESS_TIMEOUT_SECONDS,
        ),
    )


def _traceparent(payload: bytes) -> str:
    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(decoded, dict):
        return ""
    value = decoded.get("lf_traceparent")
    return value if isinstance(value, str) else ""


__all__ = [
    "DOCUMENT_PROCESS_MAX_RETRIES",
    "DOCUMENT_PROCESS_TIMEOUT_SECONDS",
    "DocumentProcessTaskDependencies",
    "QUEUE_DOCUMENT_PROCESS",
    "TYPE_DOCUMENT_PROCESS",
    "document_process_task",
    "register_document_process_task",
]
