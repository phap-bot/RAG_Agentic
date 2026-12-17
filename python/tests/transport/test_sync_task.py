from datetime import datetime, timedelta, timezone
from threading import Event
import time

import pytest

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.models.embedding_concurrency import _background_task
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskIDConflictError,
    TaskOptions,
)


def _wait(event: Event):
    assert event.wait(2), "timed out waiting for Lite task"


def test_executor_dispatches_with_retry_metadata_and_background_scope():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    done = Event()
    observations = []

    def handler(context, task):
        observations.append((context.retry.retried, context.retry.max_retry, task.type, _background_task.get()))
        done.set()

    executor.register_handler("image:multimodal", handler)
    info = executor.enqueue(
        Task("image:multimodal", b"payload"), TaskOptions(max_retry=3)
    )
    _wait(done)

    assert info.queue == "sync"
    assert info.type == "image:multimodal"
    assert observations == [(0, 3, "image:multimodal", True)]
    assert not _background_task.get()


def test_executor_uses_new_task_options_and_enqueue_options_override():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    done = Event()
    observed = []
    executor.register_handler(
        "test:options",
        lambda context, _task: (observed.append(context.retry.max_retry), done.set()),
    )
    task = Task("test:options", options=TaskOptions(max_retry=4))

    executor.enqueue(task, TaskOptions(max_retry=1))
    _wait(done)
    assert observed == [1]
    assert task.options.max_retry == 4


def test_executor_resolves_process_in_and_process_at_as_delays():
    delays = []
    executor = SyncTaskExecutor(sleeper=delays.append)
    done = Event()
    executor.register_handler("test:delay", lambda _ctx, _task: done.set())
    executor.enqueue(
        Task("test:delay"),
        TaskOptions(process_in_seconds=0.25, max_retry=0),
    )
    _wait(done)

    at = datetime.now(timezone.utc) + timedelta(seconds=30)
    done.clear()
    executor.enqueue(
        Task("test:delay"),
        TaskOptions(process_at=at, process_in_seconds=60, max_retry=0),
    )
    _wait(done)
    assert len(delays) == 2
    assert delays[0] == 0.25
    assert 0 < delays[1] <= 30


def test_executor_applies_timeout_and_earlier_deadline():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    results = []
    done = Event()
    earlier = datetime.now(timezone.utc) + timedelta(seconds=20)

    def handler(context, _task):
        results.append(context.remaining_seconds())
        done.set()

    executor.register_handler("test:deadline", handler)
    executor.enqueue(
        Task("test:deadline"),
        TaskOptions(timeout_seconds=60, deadline=earlier),
    )
    _wait(done)
    assert results[0] is not None and 0 < results[0] <= 20


def test_executor_has_no_default_deadline_and_honors_timeout_without_deadline():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    seen = []
    done = Event()

    def handler(context, task):
        seen.append((task.type, context.remaining_seconds()))
        if len(seen) == 2:
            done.set()

    executor.register_handler("test:unbounded", handler)
    executor.register_handler("test:timeout-only", handler)
    executor.enqueue(Task("test:unbounded"), TaskOptions(max_retry=0))
    executor.enqueue(
        Task("test:timeout-only"),
        TaskOptions(max_retry=0, timeout_seconds=45),
    )
    _wait(done)
    observed = dict(seen)
    assert observed["test:unbounded"] is None
    assert 0 < observed["test:timeout-only"] <= 45


def test_zero_retry_runs_once_and_failure_hook_gets_live_bounded_context():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    attempts = []
    hook_called = Event()
    hook_observation = []

    def handler(context, _task):
        attempts.append(context.retry)
        raise RuntimeError("failed")

    def final_failure(context, task, error):
        hook_observation.append((context.is_cancelled(), context.remaining_seconds(), context.retry, task.type, str(error)))
        hook_called.set()

    executor.register_handler("test:fail", handler)
    executor.set_final_failure_hook(final_failure)
    executor.enqueue(Task("test:fail"), TaskOptions(max_retry=0))
    _wait(hook_called)

    assert len(attempts) == 1
    assert hook_observation[0][0] is False
    assert 0 < hook_observation[0][1] <= 30
    assert hook_observation[0][2:] == (
        attempts[0], "test:fail", "failed"
    )


def test_final_failure_hook_is_not_called_after_success():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    done = Event()
    hook_called = Event()
    executor.register_handler("test:success", lambda _ctx, _task: done.set())
    executor.set_final_failure_hook(lambda *_args: hook_called.set())
    executor.enqueue(Task("test:success"), TaskOptions(max_retry=0))

    _wait(done)
    assert not hook_called.wait(0.05)


def test_skip_retry_stops_without_backoff_and_preserves_retry_error():
    delays = []
    executor = SyncTaskExecutor(sleeper=delays.append)
    hook_called = Event()
    errors = []

    def handler(_context, _task):
        raise RuntimeError("invalid input") from SkipRetryError("permanent")

    executor.register_handler("test:skip", handler)
    executor.set_final_failure_hook(lambda _ctx, _task, error: (errors.append(error), hook_called.set()))
    executor.enqueue(Task("test:skip"), TaskOptions(max_retry=10))
    _wait(hook_called)

    assert delays == []
    assert isinstance(errors[0].__cause__, SkipRetryError)


def test_handler_panic_is_recovered_and_final_failure_hook_still_runs():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    hook_called = Event()
    failures = []
    executor.register_handler(
        "test:panic",
        lambda _ctx, _task: (_ for _ in ()).throw(KeyboardInterrupt("panic")),
    )
    executor.set_final_failure_hook(
        lambda _ctx, _task, error: (failures.append(error), hook_called.set())
    )
    executor.enqueue(Task("test:panic"), TaskOptions(max_retry=0))
    _wait(hook_called)
    assert "panicked: panic" in str(failures[0])


def test_task_id_conflict_is_queue_scoped_and_reservation_releases_after_finish():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    entered = Event()
    release = Event()
    finished = Event()

    def handler(_context, _task):
        entered.set()
        release.wait(2)
        finished.set()

    executor.register_handler("test:id", handler)
    task = Task("test:id")
    info = executor.enqueue(task, TaskOptions(task_id="same", queue="wiki", max_retry=0))
    assert info.id == "same"
    _wait(entered)

    with pytest.raises(TaskIDConflictError):
        executor.enqueue(task, TaskOptions(task_id="same", queue="wiki", max_retry=0))
    other_queue = executor.enqueue(
        task, TaskOptions(task_id="same", queue="other", max_retry=0)
    )
    assert other_queue.id == "same"

    release.set()
    _wait(finished)
    deadline = time.monotonic() + 2
    while executor._pending_ids and time.monotonic() < deadline:
        time.sleep(0.001)
    assert executor._pending_ids == set()
    assert executor.enqueue(
        task, TaskOptions(task_id="same", queue="wiki", max_retry=0)
    ).id == "same"


def test_default_retry_backoff_caps_at_thirty_seconds():
    delays = []
    executor = SyncTaskExecutor(sleeper=delays.append)
    done = Event()
    calls = []

    def handler(_context, _task):
        calls.append(None)
        if len(calls) == 8:
            done.set()
            return
        raise RuntimeError("retry")

    executor.register_handler("test:backoff", handler)
    executor.enqueue(Task("test:backoff"), TaskOptions(max_retry=7))
    _wait(done)
    assert delays == [5, 10, 15, 20, 25, 30, 30]


def test_unknown_handler_is_rejected_before_execution():
    executor = SyncTaskExecutor()
    with pytest.raises(LookupError, match="no handler registered"):
        executor.enqueue(Task("test:missing"))

