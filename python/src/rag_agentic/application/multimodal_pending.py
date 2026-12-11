"""Redis/Lite fan-in counter for image multimodal tasks.

Ported from ``multimodal_pending_counter.go``. Batch ownership is checked in
the same atomic operation as decrement/delete so a stale parse worker cannot
consume or remove the counter seeded by a newer reparse.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from threading import Lock
import logging
import time
from threading import Event
from typing import Any, Protocol

from redis import Redis
from opentelemetry.context import Context

from rag_agentic.tracing.langfuse import traceparent_from_context


COUNTER_TTL_SECONDS = 24 * 60 * 60

_LITE_LOCK = Lock()
_LITE_COUNTS: dict[str, int] = {}
_LITE_BATCHES: dict[str, str] = {}
logger = logging.getLogger(__name__)

_DECREMENT_SCRIPT = """
if (redis.call('GET', KEYS[2]) or '') ~= ARGV[1] then
    return {0, 0}
end
return {1, redis.call('DECRBY', KEYS[1], ARGV[2])}
"""

_DELETE_SCRIPT = """
if (redis.call('GET', KEYS[2]) or '') ~= ARGV[1] then
    return 0
end
return redis.call('DEL', KEYS[1], KEYS[2])
"""


def multimodal_pending_key(knowledge_id: str) -> str:
    return f"multimodal:pending:{knowledge_id}"


class MultimodalPendingCounter:
    """Batch-owned pending counter backed by Redis or a process-local Lite map."""

    def __init__(self, client: Redis | None = None):
        self._client = client

    def seed(self, key: str, batch: str, count: int) -> None:
        if self._client is not None:
            with self._client.pipeline(transaction=True) as pipeline:
                pipeline.set(key, count, ex=COUNTER_TTL_SECONDS)
                pipeline.set(key + ":batch", batch, ex=COUNTER_TTL_SECONDS)
                pipeline.execute()
            return
        with _LITE_LOCK:
            _LITE_COUNTS[key] = count
            _LITE_BATCHES[key] = batch

    def decrement(self, key: str, batch: str, by: int = 1) -> tuple[int, bool]:
        if self._client is not None:
            result = self._client.eval(
                _DECREMENT_SCRIPT, 2, key, key + ":batch", batch, by
            )
            return int(result[1]), int(result[0]) == 1
        with _LITE_LOCK:
            if _LITE_BATCHES.get(key, "") != batch:
                return 0, False
            pending = _LITE_COUNTS.get(key, 0) - by
            _LITE_COUNTS[key] = pending
            return pending, True

    def delete(self, key: str, batch: str) -> None:
        if self._client is not None:
            self._client.eval(_DELETE_SCRIPT, 2, key, key + ":batch", batch)
            return
        with _LITE_LOCK:
            if _LITE_BATCHES.get(key, "") == batch:
                _LITE_COUNTS.pop(key, None)
                _LITE_BATCHES.pop(key, None)


class TaskEnqueuer(Protocol):
    def enqueue(self, task: Any) -> Any: ...


def enqueue_with_retry(
    enqueuer: TaskEnqueuer,
    task: Any,
    *,
    cancellation_event: Event | None = None,
    attempts: int = 3,
    backoff_seconds: float = 0.5,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Retry post-process enqueue with linear backoff, stopping on cancellation."""
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    last_error: Exception | None = None
    task_type = _task_type(task)
    for attempt in range(1, attempts + 1):
        try:
            enqueuer.enqueue(task)
            return
        except Exception as error:
            last_error = error
        if attempt == attempts:
            break
        delay = attempt * backoff_seconds
        if cancellation_event is not None:
            if cancellation_event.wait(delay):
                raise RuntimeError(
                    f"enqueue {task_type}: cancelled (last error: {last_error})"
                ) from last_error
        else:
            sleeper(delay)
    raise RuntimeError(
        f"enqueue {task_type} after {attempts} attempts: {last_error}"
    ) from last_error


def finalize_multimodal_images(
    counter: MultimodalPendingCounter,
    payload: Mapping[str, Any],
    enqueuer: TaskEnqueuer | None,
    *,
    task_factory: Callable[[dict[str, Any]], Any],
    trace_context: Context | None = None,
    cancellation_event: Event | None = None,
    attempts: int = 3,
    backoff_seconds: float = 0.5,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Count an image and enqueue post-process once the batch is drained.

    Redis decrement errors trigger a best-effort post-process enqueue so an
    outage cannot strand a knowledge record in ``processing``. A failed
    enqueue leaves the zero counter and batch token intact for the task retry.
    """
    knowledge_id = str(payload.get("knowledge_id", ""))
    batch = str(payload.get("counter_batch", ""))
    key = multimodal_pending_key(knowledge_id)
    try:
        pending, current = counter.decrement(key, batch, 1)
    except Exception:
        logger.exception("multimodal counter decrement failed; enqueueing fallback")
        _enqueue_post_process(
            payload,
            enqueuer,
            task_factory,
            trace_context=trace_context,
            cancellation_event=cancellation_event,
            attempts=attempts,
            backoff_seconds=backoff_seconds,
            sleeper=sleeper,
        )
        return

    if not current or pending > 0:
        return

    _enqueue_post_process(
        payload,
        enqueuer,
        task_factory,
        trace_context=trace_context,
        cancellation_event=cancellation_event,
        attempts=attempts,
        backoff_seconds=backoff_seconds,
        sleeper=sleeper,
    )
    counter.delete(key, batch)


def _enqueue_post_process(
    payload: Mapping[str, Any],
    enqueuer: TaskEnqueuer | None,
    task_factory: Callable[[dict[str, Any]], Any],
    *,
    trace_context: Context | None,
    cancellation_event: Event | None,
    attempts: int,
    backoff_seconds: float,
    sleeper: Callable[[float], None],
) -> None:
    if enqueuer is None:
        return
    post_process_payload = {
        field: payload[field]
        for field in (
            "tenant_id",
            "knowledge_id",
            "knowledge_base_id",
            "language",
            "attempt",
        )
        if field in payload
    }
    traceparent = traceparent_from_context(trace_context)
    if traceparent:
        post_process_payload["lf_traceparent"] = traceparent
    task = task_factory(post_process_payload)
    enqueue_with_retry(
        enqueuer,
        task,
        cancellation_event=cancellation_event,
        attempts=attempts,
        backoff_seconds=backoff_seconds,
        sleeper=sleeper,
    )


def _task_type(task: Any) -> str:
    if isinstance(task, Mapping):
        return str(task.get("type", "task"))
    task_type = getattr(task, "type", None)
    if callable(task_type):
        task_type = task_type()
    return str(task_type or "task")
