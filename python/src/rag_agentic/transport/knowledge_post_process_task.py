"""Register knowledge post-processing with the Python Lite executor."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import timedelta
import json

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessDependencies,
    handle_knowledge_post_process_task,
)
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent

TYPE_KNOWLEDGE_POST_PROCESS = "knowledge:post_process"
QUEUE_POST_PROCESS = "postprocess"


@dataclass(frozen=True, slots=True)
class KnowledgePostProcessTaskDependencies:
    """Runtime policy and storage dependencies for the post-process worker."""

    application: KnowledgePostProcessDependencies


def register_knowledge_post_process_task(
    executor: SyncTaskExecutor,
    dependencies: KnowledgePostProcessTaskDependencies,
) -> None:
    """Bind the stateful handler and its child-task enqueuer to Lite workers.

    Register handlers for each child task type before this handler is run.
    ``SyncTaskExecutor`` rejects unregistered child task types; the application
    fan-out then releases the corresponding seeded counter slots.
    """
    application = replace(dependencies.application, task_enqueuer=executor)

    def handle(_context: TaskExecutionContext, task: Task) -> None:
        traceparent = _traceparent(task.payload)
        trace_context = attach_traceparent(otel_context.get_current(), traceparent)
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            handle_knowledge_post_process_task(task.payload, application)
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_KNOWLEDGE_POST_PROCESS, handle)


def knowledge_post_process_task(payload: bytes) -> Task:
    """Create the upstream image handler's post-process task envelope."""
    return Task(
        type=TYPE_KNOWLEDGE_POST_PROCESS,
        payload=payload,
        options=TaskOptions(
            queue=QUEUE_POST_PROCESS,
            max_retry=3,
            timeout_seconds=timedelta(minutes=30).total_seconds(),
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
    "KnowledgePostProcessTaskDependencies",
    "QUEUE_POST_PROCESS",
    "TYPE_KNOWLEDGE_POST_PROCESS",
    "knowledge_post_process_task",
    "register_knowledge_post_process_task",
]
