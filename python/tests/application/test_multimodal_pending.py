from threading import Event

import fakeredis
import pytest
from opentelemetry.context import Context

import rag_agentic.application.multimodal_pending as pending_module
from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    enqueue_with_retry,
    finalize_multimodal_images,
    multimodal_pending_key,
)


def test_local_counter_changes_only_for_current_batch_and_deletes_by_owner():
    counter = MultimodalPendingCounter()
    key = "multimodal:pending:k-local-test"
    counter.delete(key, "batch-old")

    counter.seed(key, "batch-a", 2)
    assert counter.decrement(key, "batch-old", 1) == (0, False)
    assert counter.decrement(key, "batch-a", 1) == (1, True)
    counter.delete(key, "batch-old")
    assert counter.decrement(key, "batch-a", 1) == (0, True)
    counter.delete(key, "batch-a")
    assert counter.decrement(key, "batch-a", 1) == (0, False)


def test_legacy_empty_batch_keeps_missing_counter_fallback():
    counter = MultimodalPendingCounter()
    key = "multimodal:pending:k-legacy-empty-batch"

    assert counter.decrement(key, "", 1) == (-1, True)
    counter.delete(key, "")


def test_redis_counter_is_atomic_and_protects_reparsed_batch():
    client = fakeredis.FakeRedis(decode_responses=True)
    counter = MultimodalPendingCounter(client)
    key = "multimodal:pending:k-redis-test"

    counter.seed(key, "new-batch", 3)

    assert client.ttl(key) > 0
    assert client.ttl(key + ":batch") > 0
    assert counter.decrement(key, "old-batch", 1) == (0, False)
    assert client.get(key) == "3"
    assert counter.decrement(key, "new-batch", 2) == (1, True)
    counter.delete(key, "old-batch")
    assert client.get(key) == "1"
    counter.delete(key, "new-batch")
    assert client.exists(key, key + ":batch") == 0
    assert counter.decrement(key + "-legacy", "", 1) == (-1, True)
    counter.delete(key + "-legacy", "")


def test_redis_decrement_and_seed_failures_are_reported():
    client = fakeredis.FakeRedis(decode_responses=True)
    counter = MultimodalPendingCounter(client)
    key = "multimodal:pending:k-failure-test"
    assert counter.decrement(key, "batch", 1) == (0, False)
    counter.seed(key, "batch", 1)

    class BrokenRedis:
        def pipeline(self, transaction=True):
            raise OSError("redis unavailable")

    with pytest.raises(OSError, match="redis unavailable"):
        MultimodalPendingCounter(BrokenRedis()).seed(key, "next", 1)
class Enqueuer:
    def __init__(self, failures=0):
        self.failures = failures
        self.calls = []

    def enqueue(self, task):
        self.calls.append(task)
        if len(self.calls) <= self.failures:
            raise ConnectionError("queue unavailable")


def _payload(batch="batch-finalize"):
    return {
        "tenant_id": 8,
        "knowledge_id": "k-finalize-test",
        "knowledge_base_id": "kb",
        "language": "vi-VN",
        "attempt": 12,
        "counter_batch": batch,
    }


def test_enqueue_with_retry_recovers_and_preserves_attempt_count():
    enqueuer = Enqueuer(failures=1)
    delays = []

    enqueue_with_retry(
        enqueuer, {"type": "knowledge:post_process"},
        backoff_seconds=0.5, sleeper=delays.append,
    )

    assert len(enqueuer.calls) == 2
    assert delays == [0.5]


def test_enqueue_with_retry_stops_after_three_tries_or_cancellation():
    task = {"type": "knowledge:post_process"}
    enqueuer = Enqueuer(failures=3)
    with pytest.raises(RuntimeError, match="after 3 attempts") as caught:
        enqueue_with_retry(enqueuer, task, backoff_seconds=0, sleeper=lambda _delay: None)
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert len(enqueuer.calls) == 3

    cancelled = Enqueuer(failures=3)
    cancellation = Event()
    cancellation.set()
    with pytest.raises(RuntimeError, match="cancelled"):
        enqueue_with_retry(cancelled, task, cancellation_event=cancellation)
    assert len(cancelled.calls) == 1


def test_finalizer_waits_for_all_images_then_enqueues_and_deletes_current_batch():
    counter = MultimodalPendingCounter()
    key = multimodal_pending_key("k-finalize-test")
    counter.seed(key, "batch-finalize", 2)
    enqueuer = Enqueuer()
    tasks = []

    finalize_multimodal_images(
        counter, _payload(), enqueuer,
        task_factory=lambda data: tasks.append(data) or {"type": "knowledge:post_process", "payload": data},
        backoff_seconds=0, sleeper=lambda _delay: None,
    )
    assert enqueuer.calls == []

    finalize_multimodal_images(
        counter, _payload(), enqueuer,
        task_factory=lambda data: tasks.append(data) or {"type": "knowledge:post_process", "payload": data},
        backoff_seconds=0, sleeper=lambda _delay: None,
    )

    assert len(enqueuer.calls) == 1
    assert tasks == [{
        "tenant_id": 8, "knowledge_id": "k-finalize-test", "knowledge_base_id": "kb",
        "language": "vi-VN", "attempt": 12,
    }]
    assert counter.decrement(key, "batch-finalize", 1) == (0, False)


def test_failed_enqueue_keeps_zero_counter_for_retry_and_stale_batch_cannot_drain():
    counter = MultimodalPendingCounter()
    key = multimodal_pending_key("k-finalize-test")
    counter.seed(key, "batch-finalize", 1)
    failing = Enqueuer(failures=3)
    def factory(data):
        return {"type": "knowledge:post_process", "payload": data}

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        finalize_multimodal_images(
            counter, _payload(), failing, task_factory=factory,
            backoff_seconds=0, sleeper=lambda _delay: None,
        )
    retry = Enqueuer()
    finalize_multimodal_images(
        counter, _payload(), retry, task_factory=factory,
        backoff_seconds=0, sleeper=lambda _delay: None,
    )
    assert len(retry.calls) == 1

    # A fresh parse owns the replacement counter; the stale finalizer cannot decrement it.
    counter.seed(key, "new-batch", 3)
    stale = Enqueuer()
    finalize_multimodal_images(
        counter, _payload("batch-finalize"), stale, task_factory=factory,
        backoff_seconds=0, sleeper=lambda _delay: None,
    )
    assert stale.calls == []
    assert counter.decrement(key, "new-batch", 0) == (3, True)


def test_redis_decrement_failure_falls_back_to_postprocess_enqueue():
    class BrokenCounter:
        def decrement(self, *_args):
            raise OSError("redis down")

    enqueuer = Enqueuer()
    finalize_multimodal_images(
        BrokenCounter(), _payload(), enqueuer,
        task_factory=lambda data: {"type": "knowledge:post_process", "payload": data},
        backoff_seconds=0, sleeper=lambda _delay: None,
    )
    assert len(enqueuer.calls) == 1


def test_finalizer_propagates_traceparent_to_postprocess_task(monkeypatch):
    counter = MultimodalPendingCounter()
    key = multimodal_pending_key("k-finalize-test")
    counter.seed(key, "batch-finalize", 1)
    enqueuer = Enqueuer()
    tasks = []
    monkeypatch.setattr(
        pending_module, "traceparent_from_context", lambda context: "trace-parent"
    )

    finalize_multimodal_images(
        counter, _payload(), enqueuer,
        task_factory=lambda data: tasks.append(data) or {"type": "postprocess"},
        trace_context=Context(),
        backoff_seconds=0, sleeper=lambda _delay: None,
    )

    assert tasks[0]["lf_traceparent"] == "trace-parent"
