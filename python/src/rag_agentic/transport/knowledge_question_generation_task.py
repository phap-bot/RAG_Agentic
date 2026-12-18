"""Register batched question-generation work on the Lite executor."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_question_generation import (
    QuestionGenerationDependencies,
    handle_question_generation_task,
)
from rag_agentic.transport.knowledge_post_process_tasks import (
    QUEUE_QUESTION,
    TYPE_QUESTION_GENERATION,
)
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent

QUESTION_GENERATION_MAX_RETRIES = 3
QUESTION_GENERATION_TIMEOUT_SECONDS = timedelta(minutes=30).total_seconds()


@dataclass(frozen=True, slots=True)
class QuestionGenerationTaskDependencies:
    application: QuestionGenerationDependencies


def register_question_generation_task(
    executor: SyncTaskExecutor,
    dependencies: QuestionGenerationTaskDependencies,
) -> None:
    def handle(context: TaskExecutionContext, task: Task) -> None:
        trace_context = attach_traceparent(
            otel_context.get_current(), _traceparent(task.payload)
        )
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            handle_question_generation_task(
                task.payload, context, dependencies.application
            )
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_QUESTION_GENERATION, handle)


def question_generation_task(payload: bytes) -> Task:
    return Task(
        type=TYPE_QUESTION_GENERATION,
        payload=payload,
        options=TaskOptions(
            queue=QUEUE_QUESTION,
            max_retry=QUESTION_GENERATION_MAX_RETRIES,
            timeout_seconds=QUESTION_GENERATION_TIMEOUT_SECONDS,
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
    "QUESTION_GENERATION_MAX_RETRIES",
    "QUESTION_GENERATION_TIMEOUT_SECONDS",
    "QuestionGenerationTaskDependencies",
    "question_generation_task",
    "register_question_generation_task",
]
