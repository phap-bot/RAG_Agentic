"""In-process task executor for Lite deployments without Redis.

This is the Python counterpart of Go ``router.SyncTaskExecutor``. It keeps
task handlers independent from the queue implementation while preserving the
Lite executor's retries, deadlines, task-ID reservations, and failure hook.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from threading import Event, Lock, Thread, Timer
import time
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.image_task_lifecycle import (
    RetryMetadata,
    SkipRetryError,
)
from rag_agentic.models.embedding_concurrency import background_task

logger = logging.getLogger(__name__)

DEFAULT_MAX_RETRIES = 25
FINAL_FAILURE_TIMEOUT_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class TaskOptions:
    """The subset of task options honored by the Go Lite executor."""

    task_id: str | None = None
    queue: str | None = None
    process_in_seconds: float | None = None
    process_at: datetime | None = None
    max_retry: int | None = None
    timeout_seconds: float | None = None
    deadline: datetime | None = None


@dataclass(frozen=True, slots=True)
class Task:
    type: str
    payload: bytes = b""
    options: TaskOptions = field(default_factory=TaskOptions)


@dataclass(frozen=True, slots=True)
class TaskInfo:
    id: str
    queue: str
    type: str


@dataclass(frozen=True, slots=True)
class TaskExecutionContext:
    """Cooperative cancellation/deadline and retry state for one attempt."""

    cancellation_event: Event
    retry: RetryMetadata
    deadline: datetime | None

    def is_cancelled(self) -> bool:
        return self.cancellation_event.is_set() or (
            self.deadline is not None and datetime.now(timezone.utc) >= self.deadline
        )

    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return max(0.0, (self.deadline - datetime.now(timezone.utc)).total_seconds())


class TaskHandler(Protocol):
    def __call__(self, context: TaskExecutionContext, task: Task) -> None: ...


FinalFailureHook = Callable[[TaskExecutionContext, Task, Exception], None]


class TaskIDConflictError(RuntimeError):
    """A task with the same queue-scoped ID is still pending."""


class SyncTaskExecutor:
    """Dispatch registered tasks on background threads without Redis."""

    def __init__(
        self,
        *,
        sleeper: Callable[[float], None] = time.sleep,
        thread_factory: Callable[..., Thread] = Thread,
    ) -> None:
        self._handlers: dict[str, TaskHandler] = {}
        self._pending_ids: set[str] = set()
        self._on_final_failure: FinalFailureHook | None = None
        self._lock = Lock()
        self._sleep = sleeper
        self._thread_factory = thread_factory

    def register_handler(self, task_type: str, handler: TaskHandler) -> None:
        with self._lock:
            self._handlers[task_type] = handler

    def set_final_failure_hook(self, hook: FinalFailureHook | None) -> None:
        with self._lock:
            self._on_final_failure = hook

    def enqueue(self, task: Task, options: TaskOptions | None = None) -> TaskInfo:
        with self._lock:
            handler = self._handlers.get(task.type)
            final_failure_hook = self._on_final_failure
        if handler is None:
            raise LookupError(
                f"sync task executor: no handler registered for type {task.type!r}"
            )

        resolved = _resolve_options(task.options, options or TaskOptions())
        task_id = resolved.task_id or str(uuid4())
        id_key = f"{resolved.queue}\0{task_id}" if resolved.task_id else ""
        if id_key:
            with self._lock:
                if id_key in self._pending_ids:
                    raise TaskIDConflictError(
                        f"task id {task_id!r} is already pending on queue {resolved.queue!r}"
                    )
                self._pending_ids.add(id_key)

        info = TaskInfo(id=task_id, queue="sync", type=task.type)
        thread = self._thread_factory(
            target=self._run,
            args=(task, info, resolved, handler, final_failure_hook, id_key),
            name=f"sync-task-{task.type}-{task_id}",
            daemon=True,
        )
        try:
            thread.start()
        except Exception:
            if id_key:
                with self._lock:
                    self._pending_ids.discard(id_key)
            raise
        return info

    def _run(
        self,
        task: Task,
        info: TaskInfo,
        options: TaskOptions,
        handler: TaskHandler,
        final_failure_hook: FinalFailureHook | None,
        id_key: str,
    ) -> None:
        try:
            delay = _resolved_delay(options)
            if delay > 0:
                self._sleep(delay)

            started = time.monotonic()
            logger.info("[SyncTask] Executing task type=%s id=%s", task.type, info.id)
            last_error: Exception | None = None
            for retry_count in range(options.max_retry + 1):
                if retry_count:
                    backoff = min(retry_count * 5.0, 30.0)
                    logger.info(
                        "[SyncTask] Retrying task type=%s id=%s attempt=%d/%d backoff=%.1fs",
                        task.type,
                        info.id,
                        retry_count,
                        options.max_retry,
                        backoff,
                    )
                    self._sleep(backoff)

                context = _attempt_context(options, retry_count)
                timer = _deadline_timer(context)
                try:
                    with background_task():
                        handler(context, task)
                    last_error = None
                except BaseException as error:
                    # Go's task middleware recovers panics into ordinary
                    # handler errors so the retry/final-failure policy runs.
                    if isinstance(error, Exception):
                        last_error = error
                    else:
                        last_error = RuntimeError(
                            f"task {task.type} panicked: {error}"
                        )
                        last_error.__cause__ = error
                finally:
                    if timer is not None:
                        timer.cancel()
                    context.cancellation_event.set()

                if last_error is None:
                    logger.info(
                        "[SyncTask] Task completed type=%s id=%s elapsed=%.3fs",
                        task.type,
                        info.id,
                        time.monotonic() - started,
                    )
                    return
                if _is_skip_retry(last_error):
                    break

            assert last_error is not None
            logger.error(
                "[SyncTask] Task failed after retries type=%s id=%s elapsed=%.3fs error=%s",
                task.type,
                info.id,
                time.monotonic() - started,
                last_error,
            )
            if final_failure_hook is not None:
                self._run_final_failure_hook(
                    final_failure_hook,
                    task,
                    last_error,
                    RetryMetadata(retry_count, options.max_retry),
                )
        finally:
            if id_key:
                with self._lock:
                    self._pending_ids.discard(id_key)

    def _run_final_failure_hook(
        self,
        hook: FinalFailureHook,
        task: Task,
        error: Exception,
        retry: RetryMetadata,
    ) -> None:
        deadline = datetime.now(timezone.utc).timestamp() + FINAL_FAILURE_TIMEOUT_SECONDS
        context = TaskExecutionContext(
            cancellation_event=Event(),
            retry=retry,
            deadline=datetime.fromtimestamp(deadline, tz=timezone.utc),
        )
        timer = _deadline_timer(context)
        try:
            hook(context, task, error)
        except BaseException:
            logger.exception("[SyncTask] final-failure hook failed for %s", task.type)
        finally:
            if timer is not None:
                timer.cancel()
            context.cancellation_event.set()


def _resolve_options(task_options: TaskOptions, enqueue_options: TaskOptions) -> TaskOptions:
    values: dict[str, Any] = {}
    for name in TaskOptions.__dataclass_fields__:
        override = getattr(enqueue_options, name)
        original = getattr(task_options, name)
        values[name] = override if override is not None else original
    result = TaskOptions(**values)
    return TaskOptions(
        task_id=result.task_id,
        queue=result.queue or "default",
        process_in_seconds=result.process_in_seconds,
        process_at=result.process_at,
        max_retry=max(0, result.max_retry if result.max_retry is not None else DEFAULT_MAX_RETRIES),
        timeout_seconds=result.timeout_seconds,
        deadline=result.deadline,
    )


def _resolved_delay(options: TaskOptions) -> float:
    if options.process_at is not None:
        at = options.process_at
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
        return (at - datetime.now(timezone.utc)).total_seconds()
    return options.process_in_seconds or 0.0


def _attempt_context(options: TaskOptions, retry_count: int) -> TaskExecutionContext:
    deadline = options.deadline
    if deadline is not None and deadline.tzinfo is None:
        deadline = deadline.replace(tzinfo=timezone.utc)
    if options.timeout_seconds is not None and options.timeout_seconds > 0:
        timeout_deadline = datetime.fromtimestamp(
            datetime.now(timezone.utc).timestamp() + options.timeout_seconds,
            tz=timezone.utc,
        )
        if deadline is None or timeout_deadline < deadline:
            deadline = timeout_deadline
    return TaskExecutionContext(
        cancellation_event=Event(),
        retry=RetryMetadata(retry_count, options.max_retry),
        deadline=deadline,
    )


def _deadline_timer(context: TaskExecutionContext) -> Timer | None:
    remaining = context.remaining_seconds()
    if remaining is None:
        return None
    timer = Timer(max(0.0, remaining), context.cancellation_event.set)
    timer.daemon = True
    timer.start()
    return timer


def _is_skip_retry(error: BaseException) -> bool:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, SkipRetryError):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False
