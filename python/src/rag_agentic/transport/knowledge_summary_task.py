"""Register the document-summary worker on the Lite task executor."""

from __future__ import annotations

from dataclasses import dataclass
import json

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_summary_generation import (
    SummaryGenerationDependencies,
    handle_summary_generation_task,
)
from rag_agentic.transport.knowledge_post_process_tasks import (
    TYPE_SUMMARY_GENERATION,
)
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
)
from rag_agentic.tracing.langfuse import attach_traceparent


@dataclass(frozen=True, slots=True)
class KnowledgeSummaryTaskDependencies:
    application: SummaryGenerationDependencies


def register_knowledge_summary_task(
    executor: SyncTaskExecutor,
    dependencies: KnowledgeSummaryTaskDependencies,
) -> None:
    """Bind task tracing and retry metadata to the application workflow."""

    def handle(context: TaskExecutionContext, task: Task) -> None:
        trace_context = attach_traceparent(
            otel_context.get_current(), _traceparent(task.payload)
        )
        token = (
            otel_context.attach(trace_context) if trace_context is not None else None
        )
        try:
            handle_summary_generation_task(
                task.payload, context, dependencies.application
            )
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_SUMMARY_GENERATION, handle)


def _traceparent(payload: bytes) -> str:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(value, dict):
        return ""
    traceparent = value.get("lf_traceparent")
    return traceparent if isinstance(traceparent, str) else ""


__all__ = [
    "KnowledgeSummaryTaskDependencies",
    "register_knowledge_summary_task",
]
