"""Register the application image handler with the Python Lite executor."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import timedelta
import json
from typing import Any

from opentelemetry import context as otel_context

from rag_agentic.application.image_multimodal_handler import (
    handle_image_multimodal_task,
)
from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseRepository,
    KnowledgeRepository,
)
from rag_agentic.application.multimodal_pending import MultimodalPendingCounter
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent

TYPE_IMAGE_MULTIMODAL = "image:multimodal"
TYPE_KNOWLEDGE_POST_PROCESS = "knowledge:post_process"
QUEUE_POST_PROCESS = "postprocess"


ResolveVLM = Callable[[Mapping[str, Any], TaskExecutionContext], tuple[Any, Any]]
ProcessImage = Callable[
    [Mapping[str, Any], Any, Any, dict[str, Any], TaskExecutionContext], None
]


@dataclass(frozen=True, slots=True)
class ImageMultimodalTaskDependencies:
    """Runtime-specific dependencies required by the application handler."""

    counter: MultimodalPendingCounter
    resolve_vlm: ResolveVLM
    process_image: ProcessImage
    knowledge_repository: KnowledgeRepository | None = None
    knowledge_base_repository: KnowledgeBaseRepository | None = None
    is_superseded: Callable[[Mapping[str, Any]], bool] | None = None
    finalize_attempts: int = 3
    finalize_backoff_seconds: float = 0.5


def register_image_multimodal_task(
    executor: SyncTaskExecutor,
    dependencies: ImageMultimodalTaskDependencies,
) -> None:
    """Bind ``image:multimodal`` tasks to the existing application workflow.

    The post-process task is enqueued back through ``executor`` and therefore
    must be registered by the caller, matching Go's paired handler
    registration. Model and persistence implementations remain injected.
    """

    def handle(context: TaskExecutionContext, task: Task) -> None:
        payload = _decode_payload(task.payload)
        trace_context = attach_traceparent(
            otel_context.get_current(), _string_value(payload.get("lf_traceparent"))
        )
        token = otel_context.attach(trace_context) if trace_context is not None else None
        try:
            handle_image_multimodal_task(
                payload,
                counter=dependencies.counter,
                enqueuer=executor,
                post_process_task_factory=_post_process_task,
                resolve_vlm=lambda image_payload: dependencies.resolve_vlm(
                    image_payload, context
                ),
                process_image=lambda image_payload, model, model_config, output: (
                    dependencies.process_image(
                        image_payload, model, model_config, output, context
                    )
                ),
                knowledge_repository=dependencies.knowledge_repository,
                knowledge_base_repository=dependencies.knowledge_base_repository,
                is_superseded=dependencies.is_superseded,
                native_retry_count=context.retry.retried,
                native_max_retry=context.retry.max_retry,
                trace_context=trace_context,
                cancellation_event=context.cancellation_event,
                finalize_attempts=dependencies.finalize_attempts,
                finalize_backoff_seconds=dependencies.finalize_backoff_seconds,
            )
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_IMAGE_MULTIMODAL, handle)


def _post_process_task(payload: dict[str, Any]) -> Task:
    return Task(
        type=TYPE_KNOWLEDGE_POST_PROCESS,
        payload=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(),
        options=TaskOptions(
            queue=QUEUE_POST_PROCESS,
            max_retry=3,
            timeout_seconds=timedelta(minutes=30).total_seconds(),
        ),
    )


def _decode_payload(raw: bytes | str) -> dict[str, Any]:
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"unmarshal image multimodal payload: {error}") from error
    if not isinstance(payload, Mapping):
        raise ValueError("unmarshal image multimodal payload: expected a JSON object")
    return dict(payload)


def _string_value(value: Any) -> str:
    return value if isinstance(value, str) else ""
