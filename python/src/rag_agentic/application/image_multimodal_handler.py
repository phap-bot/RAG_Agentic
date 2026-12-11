"""Application orchestration for one queued image-multimodal task.

This ports ``ImageMultimodalService.Handle`` while keeping queue, repositories,
model construction, and image processing behind explicit dependencies. A
Python worker can call this entry point without importing the Go/asynq runtime.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import json
import logging
from threading import Event
from typing import Any, Protocol

from opentelemetry.context import Context

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseRepository,
    KnowledgeRepository,
    RetryMetadata,
    is_final_task_attempt,
    should_drop_orphaned_multimodal,
    should_finalize_image_task,
    wrap_skip_retry,
)
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    TaskEnqueuer,
    finalize_multimodal_images,
)

logger = logging.getLogger(__name__)


class ModelResolver(Protocol):
    def __call__(self, payload: Mapping[str, Any]) -> tuple[Any, Any]: ...


class ImageProcessor(Protocol):
    def __call__(
        self,
        payload: Mapping[str, Any],
        model: Any,
        model_config: Any,
        output: dict[str, Any],
    ) -> None: ...


def handle_image_multimodal_task(
    task_payload: bytes | str | Mapping[str, Any],
    *,
    counter: MultimodalPendingCounter,
    enqueuer: TaskEnqueuer | None,
    post_process_task_factory: Callable[[dict[str, Any]], Any],
    resolve_vlm: ModelResolver,
    process_image: ImageProcessor,
    knowledge_repository: KnowledgeRepository | None = None,
    knowledge_base_repository: KnowledgeBaseRepository | None = None,
    is_superseded: Callable[[Mapping[str, Any]], bool] | None = None,
    native_retry_count: int | None = None,
    native_max_retry: int | None = None,
    fallback_retry: RetryMetadata | None = None,
    trace_context: Context | None = None,
    cancellation_event: Event | None = None,
    finalize_attempts: int = 3,
    finalize_backoff_seconds: float = 0.5,
) -> dict[str, Any] | None:
    """Run lifecycle policy for a single image task and finalize it exactly once.

    The task runner supplies retry metadata; ``resolve_vlm`` owns tenant/model
    configuration resolution; ``process_image`` owns read, OCR, persistence,
    and indexing. Stale attempts never decrement the current batch counter.
    """
    payload = _decode_payload(task_payload)
    final_attempt = is_final_task_attempt(
        native_retry_count=native_retry_count,
        native_max_retry=native_max_retry,
        fallback=fallback_retry,
    )

    if is_superseded is not None and is_superseded(payload):
        logger.info(
            "Dropping superseded multimodal attempt %s for %s",
            payload.get("attempt", 0),
            payload.get("knowledge_id", ""),
        )
        return None

    try:
        drop = should_drop_orphaned_multimodal(
            payload,
            knowledge_repository=knowledge_repository,
            knowledge_base_repository=knowledge_base_repository,
        )
    except Exception as error:
        if final_attempt:
            try:
                _finalize(
                    counter, payload, enqueuer, post_process_task_factory,
                    trace_context, cancellation_event, finalize_attempts,
                    finalize_backoff_seconds,
                )
            except Exception as finalize_error:
                raise RuntimeError(
                    f"orphan check failed: {error}; multimodal finalize failed: {finalize_error}"
                ) from error
        raise

    if drop:
        logger.info(
            "Dropping orphaned multimodal image %s for %s",
            payload.get("image_url", ""),
            payload.get("knowledge_id", ""),
        )
        _finalize(
            counter, payload, enqueuer, post_process_task_factory,
            trace_context, cancellation_event, finalize_attempts,
            finalize_backoff_seconds,
        )
        return None

    output: dict[str, Any] = {}
    task_error: Exception | None = None
    try:
        model, model_config = resolve_vlm(payload)
        model_id = _config_value(model_config, "model_id")
        output["vlm_model_id"] = model_id.strip() if isinstance(model_id, str) and model_id.strip() else "legacy_inline"
        try:
            process_image(payload, model, model_config, output)
        except Exception as error:
            wrapped = wrap_skip_retry(error)
            task_error = wrapped if isinstance(wrapped, Exception) else error
    except Exception as error:
        task_error = error

    if should_finalize_image_task(task_error, is_final_attempt=final_attempt):
        try:
            _finalize(
                counter, payload, enqueuer, post_process_task_factory,
                trace_context, cancellation_event, finalize_attempts,
                finalize_backoff_seconds,
            )
        except Exception as finalize_error:
            if task_error is None:
                raise
            task_error.add_note(f"multimodal finalize also failed: {finalize_error}")

    if task_error is not None:
        raise task_error
    return output


def _decode_payload(task_payload: bytes | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(task_payload, Mapping):
        return dict(task_payload)
    try:
        decoded = json.loads(task_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(f"unmarshal image multimodal payload: {error}") from error
    if not isinstance(decoded, Mapping):
        raise ValueError("unmarshal image multimodal payload: expected a JSON object")
    return dict(decoded)


def _config_value(config: Any, name: str) -> Any:
    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _finalize(
    counter: MultimodalPendingCounter,
    payload: Mapping[str, Any],
    enqueuer: TaskEnqueuer | None,
    task_factory: Callable[[dict[str, Any]], Any],
    trace_context: Context | None,
    cancellation_event: Event | None,
    attempts: int,
    backoff_seconds: float,
) -> None:
    finalize_multimodal_images(
        counter,
        payload,
        enqueuer,
        task_factory=task_factory,
        trace_context=trace_context,
        cancellation_event=cancellation_event,
        attempts=attempts,
        backoff_seconds=backoff_seconds,
    )
