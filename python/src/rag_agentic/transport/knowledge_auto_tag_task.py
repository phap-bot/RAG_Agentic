"""Register the knowledge auto-tag worker on the Python Lite executor."""

from __future__ import annotations

from dataclasses import dataclass
import json

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_auto_tag import KnowledgeAutoTagService
from rag_agentic.transport.knowledge_post_process_tasks import (
    TYPE_KNOWLEDGE_AUTO_TAG,
    knowledge_auto_tag_task,
)
from rag_agentic.transport.sync_task import SyncTaskExecutor, Task, TaskExecutionContext
from rag_agentic.tracing.langfuse import attach_traceparent


@dataclass(frozen=True, slots=True)
class KnowledgeAutoTagTaskDependencies:
    application: KnowledgeAutoTagService


def register_knowledge_auto_tag_task(
    executor: SyncTaskExecutor,
    dependencies: KnowledgeAutoTagTaskDependencies,
) -> None:
    def handle(_context: TaskExecutionContext, task: Task) -> None:
        trace_context = attach_traceparent(
            otel_context.get_current(), _traceparent(task.payload)
        )
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            dependencies.application.handle_task(task.payload)
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_KNOWLEDGE_AUTO_TAG, handle)


def _traceparent(raw_payload: bytes) -> str:
    try:
        payload = json.loads(raw_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    value = payload.get("lf_traceparent")
    return value if isinstance(value, str) else ""


__all__ = [
    "KnowledgeAutoTagTaskDependencies",
    "knowledge_auto_tag_task",
    "register_knowledge_auto_tag_task",
]
