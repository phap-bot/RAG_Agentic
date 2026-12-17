"""Queue contracts emitted by knowledge post-processing.

Payload keys, task names, queues, retry budgets, and timeouts mirror the Go
``KnowledgePostProcessService`` task constructors. Keeping construction here
lets the application handler remain independent from a specific queue backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
import json
from typing import Any

from rag_agentic.application.knowledge_post_process_plan import (
    QuestionGenerationBatch,
)
from rag_agentic.transport.sync_task import Task, TaskOptions

TYPE_CHUNK_EXTRACT = "chunk:extract"
TYPE_QUESTION_GENERATION = "question:generation"
TYPE_SUMMARY_GENERATION = "summary:generation"
TYPE_KNOWLEDGE_AUTO_TAG = "knowledge:auto_tag"
TYPE_WIKI_INGEST = "wiki:ingest"

QUEUE_SUMMARY = "summary"
QUEUE_GRAPH = "graph"
QUEUE_QUESTION = "question"
QUEUE_WIKI = "wiki"

WIKI_INGEST_MAX_RETRIES = 10
WIKI_INGEST_DELAY = timedelta(seconds=30)

_TRACING_KEYS = (
    "lf_trace_id",
    "lf_parent_obs_id",
    "lf_traceparent",
    "lf_user_id",
    "lf_session_id",
)


@dataclass(frozen=True, slots=True)
class PostProcessTaskContext:
    tenant_id: int
    knowledge_base_id: str
    knowledge_id: str
    language: str = ""
    attempt: int = 0
    tracing: Mapping[str, Any] | None = None


def summary_generation_task(context: PostProcessTaskContext) -> Task:
    payload = _common_payload(context)
    return _task(
        TYPE_SUMMARY_GENERATION,
        payload,
        queue=QUEUE_SUMMARY,
        max_retry=3,
        timeout=timedelta(minutes=30),
    )


def knowledge_auto_tag_task(context: PostProcessTaskContext) -> Task:
    """Automatic tagging is best effort and owns no finalizing counter slot."""
    return _task(
        TYPE_KNOWLEDGE_AUTO_TAG,
        _common_payload(context),
        queue=QUEUE_SUMMARY,
        max_retry=2,
        timeout=timedelta(minutes=2),
    )


def question_generation_tasks(
    context: PostProcessTaskContext,
    batches: tuple[QuestionGenerationBatch, ...],
) -> tuple[Task, ...]:
    tasks: list[Task] = []
    for batch in batches:
        payload = _common_payload(context)
        payload["question_count"] = batch.question_count
        payload["chunk_ids"] = list(batch.chunk_ids)
        _add_omitempty(payload, "batch_index", batch.batch_index)
        _add_omitempty(payload, "prev_chunk_id", batch.previous_chunk_id)
        _add_omitempty(payload, "next_chunk_id", batch.next_chunk_id)
        tasks.append(
            _task(
                TYPE_QUESTION_GENERATION,
                payload,
                queue=QUEUE_QUESTION,
                max_retry=3,
                timeout=timedelta(minutes=30),
            )
        )
    return tuple(tasks)


def chunk_extract_task(
    context: PostProcessTaskContext,
    *,
    chunk_id: str,
    model_id: str,
    chunk_index: int,
) -> Task:
    payload = _tracing_payload(context)
    payload.update({"tenant_id": context.tenant_id, "chunk_id": chunk_id, "model_id": model_id})
    _add_omitempty(payload, "knowledge_id", context.knowledge_id)
    _add_omitempty(payload, "attempt", context.attempt)
    _add_omitempty(payload, "chunk_index", chunk_index)
    return _task(
        TYPE_CHUNK_EXTRACT,
        payload,
        queue=QUEUE_GRAPH,
        max_retry=3,
        timeout=timedelta(minutes=30),
    )


def wiki_ingest_trigger_task(
    context: PostProcessTaskContext,
) -> Task:
    payload = _tracing_payload(context)
    payload.update(
        {"tenant_id": context.tenant_id, "knowledge_base_id": context.knowledge_base_id}
    )
    _add_omitempty(payload, "language", context.language)
    return Task(
        TYPE_WIKI_INGEST,
        _encode(payload),
        TaskOptions(
            queue=QUEUE_WIKI,
            max_retry=WIKI_INGEST_MAX_RETRIES,
            timeout_seconds=timedelta(minutes=60).total_seconds(),
            process_in_seconds=WIKI_INGEST_DELAY.total_seconds(),
        ),
    )


def _common_payload(context: PostProcessTaskContext) -> dict[str, Any]:
    payload = _tracing_payload(context)
    payload.update(
        {
            "tenant_id": context.tenant_id,
            "knowledge_base_id": context.knowledge_base_id,
            "knowledge_id": context.knowledge_id,
        }
    )
    _add_omitempty(payload, "language", context.language)
    _add_omitempty(payload, "attempt", context.attempt)
    return payload


def _tracing_payload(context: PostProcessTaskContext) -> dict[str, Any]:
    if context.tracing is None:
        return {}
    return {
        key: context.tracing[key]
        for key in _TRACING_KEYS
        if context.tracing.get(key)
    }


def _add_omitempty(payload: dict[str, Any], key: str, value: Any) -> None:
    if value:
        payload[key] = value


def _task(
    task_type: str,
    payload: Mapping[str, Any],
    *,
    queue: str,
    max_retry: int,
    timeout: timedelta,
) -> Task:
    return Task(
        task_type,
        _encode(payload),
        TaskOptions(
            queue=queue,
            max_retry=max_retry,
            timeout_seconds=timeout.total_seconds(),
        ),
    )


def _encode(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


__all__ = [
    "PostProcessTaskContext",
    "QUEUE_GRAPH",
    "QUEUE_QUESTION",
    "QUEUE_SUMMARY",
    "QUEUE_WIKI",
    "TYPE_CHUNK_EXTRACT",
    "TYPE_KNOWLEDGE_AUTO_TAG",
    "TYPE_QUESTION_GENERATION",
    "TYPE_SUMMARY_GENERATION",
    "TYPE_WIKI_INGEST",
    "chunk_extract_task",
    "knowledge_auto_tag_task",
    "question_generation_tasks",
    "summary_generation_task",
    "wiki_ingest_trigger_task",
]
