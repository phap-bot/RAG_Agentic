"""Queue image multimodal work after knowledge chunks are indexed.

This ports the post-index fan-out in Go ``knowledgeService.processChunks``.
Queue/task construction stays injectable so application logic is independent
of a specific worker transport.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import re
import time
from typing import Any, Protocol
from uuid import uuid4

from opentelemetry.context import Context

from rag_agentic.application.knowledge_chunking import PersistedKnowledgeChunk
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    TaskEnqueuer,
    enqueue_with_retry,
    multimodal_pending_key,
)
from rag_agentic.tracing.langfuse import traceparent_from_context

logger = logging.getLogger(__name__)

_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE_SRC = re.compile(r"(?i)<img\b([^>]*?)\ssrc\s*=\s*['\"]([^'\"]+)['\"]([^>]*)>")


class StoredImage(Protocol):
    original_ref: str
    serving_url: str
    source_locators: Sequence[Mapping[str, Any]]
    skip_multimodal: bool


@dataclass(frozen=True)
class ImageFanoutResult:
    planned: int
    enqueued: int
    counter_batch: str
    post_process_enqueued: bool


def image_chunk_owner(
    image_url: str, chunks: Sequence[PersistedKnowledgeChunk]
) -> str:
    """Return the unique chunk that references an exact Markdown/HTML image URL."""
    if not image_url:
        return ""
    owner = ""
    for chunk in chunks:
        # Parent context rows can repeat a child image verbatim. They are not
        # independently indexed/evidence-bearing chunks and Go's parsed chunk
        # owner lookup runs on text chunks, so exclude them from ownership.
        if (
            chunk.id
            and getattr(chunk, "chunk_type", "text") == "text"
            and image_url in _image_urls_in_content(chunk.content)
        ):
            if owner and owner != chunk.id:
                return ""
            owner = chunk.id
    return owner


def enqueue_knowledge_image_tasks(
    *,
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
    images: Sequence[StoredImage],
    chunks: Sequence[PersistedKnowledgeChunk],
    metadata: Mapping[str, str],
    process_config: Mapping[str, Any],
    language: str,
    attempt: int,
    counter: MultimodalPendingCounter,
    enqueuer: TaskEnqueuer | None,
    image_task_factory: Callable[[dict[str, Any]], Any],
    post_process_task_factory: Callable[[dict[str, Any]], Any],
    trace_context: Context | None = None,
    batch_factory: Callable[[], str] = lambda: str(uuid4()),
    retry_attempts: int = 3,
    retry_backoff_seconds: float = 0.5,
    sleeper: Callable[[float], None] | None = None,
) -> ImageFanoutResult:
    """Seed fan-in, enqueue one task per stored image, then settle unowned slots.

    A counter is batch-owned and seeded before queue writes. Task enqueue errors
    are treated as unowned slots; counter release is retried because no worker
    can otherwise drain those slots. If every task fails to enqueue, enqueue
    post-process directly so indexed text can still complete.
    """
    images = tuple(
        image for image in images if not getattr(image, "skip_multimodal", False)
    )
    if enqueuer is None:
        return ImageFanoutResult(len(images), 0, "", False)
    if not images:
        payload = _post_process_payload(
            tenant_id, knowledge_id, knowledge_base_id, language, attempt,
            trace_context,
        )
        enqueue_with_retry(
            enqueuer,
            post_process_task_factory(payload),
            attempts=retry_attempts,
            backoff_seconds=retry_backoff_seconds,
            **_sleeper_arg(sleeper),
        )
        return ImageFanoutResult(0, 0, "", True)

    batch = batch_factory()
    key = multimodal_pending_key(knowledge_id)
    counter.seed(key, batch, len(images))
    image_source_types = _parse_image_source_types(metadata.get("image_source_types", ""))
    traceparent = traceparent_from_context(trace_context)
    enqueued = 0

    for index, image in enumerate(images):
        chunk_id = image_chunk_owner(image.serving_url, chunks)
        if not chunk_id:
            logger.warning(
                "Image has no unique owning text chunk: knowledge=%s image=%s",
                knowledge_id,
                image.serving_url,
            )
        payload: dict[str, Any] = {
            "tenant_id": tenant_id,
            "knowledge_id": knowledge_id,
            "knowledge_base_id": knowledge_base_id,
            "chunk_id": chunk_id,
            "image_url": image.serving_url,
            "image_pipeline": process_config.get("image_pipeline_id", ""),
            "image_pipeline_params": process_config.get("image_pipeline_params"),
            "image_attrs_enabled": bool(process_config.get("image_attrs_enabled", False)),
            "image_actions": process_config.get("image_actions"),
            "language": language,
            "image_source_type": image_source_types.get(
                image.original_ref, metadata.get("image_source_type", "")
            ),
            "attempt": attempt,
            "image_index": index,
            "counter_batch": batch,
            "source_locators": [dict(locator) for locator in image.source_locators],
            "image_vector_enabled": bool(process_config.get("image_vector_enabled", False)),
        }
        if traceparent:
            payload["lf_traceparent"] = traceparent
        try:
            enqueuer.enqueue(image_task_factory(payload))
        except Exception:
            logger.warning(
                "Failed to enqueue image multimodal task: knowledge=%s image=%s",
                knowledge_id,
                image.serving_url,
                exc_info=True,
            )
            continue
        enqueued += 1

    if not enqueued:
        _delete_counter_best_effort(counter, key, batch)
        payload = _post_process_payload(
            tenant_id, knowledge_id, knowledge_base_id, language, attempt,
            trace_context,
        )
        enqueue_with_retry(
            enqueuer,
            post_process_task_factory(payload),
            attempts=retry_attempts,
            backoff_seconds=retry_backoff_seconds,
            **_sleeper_arg(sleeper),
        )
        return ImageFanoutResult(len(images), 0, batch, True)

    shortfall = len(images) - enqueued
    if shortfall:
        pending = _release_unowned_slots(
            counter, key, batch, shortfall, attempts=3, sleeper=sleeper
        )
        if pending is not None and pending <= 0:
            payload = _post_process_payload(
                tenant_id, knowledge_id, knowledge_base_id, language, attempt,
                trace_context,
            )
            enqueue_with_retry(
                enqueuer,
                post_process_task_factory(payload),
                attempts=retry_attempts,
                backoff_seconds=retry_backoff_seconds,
                **_sleeper_arg(sleeper),
            )
            _delete_counter_best_effort(counter, key, batch)
            return ImageFanoutResult(len(images), enqueued, batch, True)
    return ImageFanoutResult(len(images), enqueued, batch, False)


def _release_unowned_slots(
    counter: MultimodalPendingCounter,
    key: str,
    batch: str,
    count: int,
    *,
    attempts: int,
    sleeper: Callable[[float], None] | None,
) -> int | None:
    for attempt in range(1, attempts + 1):
        try:
            pending, current = counter.decrement(key, batch, count)
            return pending if current else None
        except Exception:
            logger.warning(
                "Failed to release %d unqueued multimodal slots (attempt %d/%d)",
                count,
                attempt,
                attempts,
                exc_info=True,
            )
            if attempt < attempts:
                (sleeper or time.sleep)(attempt * 0.1)
    return None


def _delete_counter_best_effort(
    counter: MultimodalPendingCounter, key: str, batch: str
) -> None:
    try:
        counter.delete(key, batch)
    except Exception:
        # The Go task path also logs and continues: a failed cleanup must not
        # prevent the post-process task from being queued.
        logger.warning(
            "Failed to delete multimodal counter for batch %s", batch, exc_info=True
        )


def _image_urls_in_content(content: str) -> set[str]:
    urls = {match[1] for match in _MARKDOWN_IMAGE.findall(content) if match[1]}
    urls.update(
        match[1].strip()
        for match in _HTML_IMAGE_SRC.findall(content)
        if match[1].strip()
    )
    return urls


def _parse_image_source_types(raw: str) -> dict[str, str]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Invalid image source metadata JSON")
        return {}
    if not isinstance(value, Mapping):
        logger.warning("Image source metadata must be a JSON object")
        return {}
    return {str(key): item for key, item in value.items() if isinstance(item, str) and item}


def _post_process_payload(
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
    language: str,
    attempt: int,
    trace_context: Context | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "tenant_id": tenant_id,
        "knowledge_id": knowledge_id,
        "knowledge_base_id": knowledge_base_id,
        "language": language,
        "attempt": attempt,
    }
    traceparent = traceparent_from_context(trace_context)
    if traceparent:
        payload["lf_traceparent"] = traceparent
    return payload


def _sleeper_arg(sleeper: Callable[[float], None] | None) -> dict[str, Any]:
    return {"sleeper": sleeper} if sleeper is not None else {}
