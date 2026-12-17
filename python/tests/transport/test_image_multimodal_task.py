import json
from threading import Event
import time

import pytest

from rag_agentic.application.multimodal_pending import (
    MultimodalPendingCounter,
    multimodal_pending_key,
)
from rag_agentic.transport.image_multimodal_task import (
    ImageMultimodalTaskDependencies,
    QUEUE_POST_PROCESS,
    TYPE_IMAGE_MULTIMODAL,
    TYPE_KNOWLEDGE_POST_PROCESS,
    register_image_multimodal_task,
)
from rag_agentic.transport.sync_task import SyncTaskExecutor, Task, TaskOptions


def _payload():
    return {
        "tenant_id": 7,
        "knowledge_id": "k-image-task",
        "knowledge_base_id": "kb-image-task",
        "chunk_id": "chunk-image-task",
        "image_url": "local://image.png",
        "counter_batch": "batch-image-task",
        "language": "vi-VN",
        "attempt": 4,
    }


def _executor_with_post_process(post_process_calls):
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    post_process_finished = Event()

    def post_process(context, task):
        post_process_calls.append((
            json.loads(task.payload),
            task.options,
            (context.retry.retried, context.retry.max_retry),
        ))
        post_process_finished.set()

    executor.register_handler(TYPE_KNOWLEDGE_POST_PROCESS, post_process)
    return executor, post_process_finished


def _wait_counter_deleted(counter, key, batch):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if not counter.decrement(key, batch, 0)[1]:
            return
        time.sleep(0.001)
    raise AssertionError("multimodal counter was not deleted")


def test_registered_image_task_runs_application_flow_and_enqueues_post_process():
    counter = MultimodalPendingCounter()
    key = multimodal_pending_key("k-image-task")
    counter.seed(key, "batch-image-task", 1)
    post_process_calls = []
    executor, post_process_finished = _executor_with_post_process(post_process_calls)
    observed = []
    register_image_multimodal_task(
        executor,
        ImageMultimodalTaskDependencies(
            counter=counter,
            resolve_vlm=lambda payload, context: _resolve(payload, context, observed),
            process_image=lambda payload, model, config, output, context: observed.append(
                ("process", model, config["model_id"], context.cancellation_event.is_set())
            ),
        ),
    )

    info = executor.enqueue(
        Task(TYPE_IMAGE_MULTIMODAL, json.dumps(_payload()).encode()),
        TaskOptions(max_retry=0),
    )
    assert info.type == TYPE_IMAGE_MULTIMODAL
    assert post_process_finished.wait(2)
    _wait_counter_deleted(counter, key, "batch-image-task")

    assert observed == [
        ("resolve", "local://image.png", (0, 0)),
        ("process", "vision-model", "vision-v1", False),
    ]
    assert len(post_process_calls) == 1
    post_payload, options, retry = post_process_calls[0]
    assert post_payload == {
        "tenant_id": 7,
        "knowledge_id": "k-image-task",
        "knowledge_base_id": "kb-image-task",
        "language": "vi-VN",
        "attempt": 4,
    }
    assert options.queue == QUEUE_POST_PROCESS
    assert options.max_retry == 3
    assert options.timeout_seconds == 1800
    assert retry == (0, 3)
    assert counter.decrement(key, "batch-image-task", 0) == (0, False)


def test_registered_image_task_preserves_retry_metadata_and_does_not_finalize_early():
    counter = MultimodalPendingCounter()
    key = multimodal_pending_key("k-image-task")
    counter.seed(key, "batch-image-task", 1)
    post_process_calls = []
    executor, post_process_finished = _executor_with_post_process(post_process_calls)
    retries = []

    def process(_payload, _model, _config, _output, context):
        retries.append((context.retry.retried, context.retry.max_retry))
        if context.retry.retried == 0:
            raise ConnectionError("temporary provider outage")

    register_image_multimodal_task(
        executor,
        ImageMultimodalTaskDependencies(
            counter=counter,
            resolve_vlm=lambda _payload, context: ("model", {}),
            process_image=process,
        ),
    )

    executor.enqueue(
        Task(TYPE_IMAGE_MULTIMODAL, json.dumps(_payload()).encode()),
        TaskOptions(max_retry=1),
    )
    assert post_process_finished.wait(2)
    _wait_counter_deleted(counter, key, "batch-image-task")

    assert retries == [(0, 1), (1, 1)]
    assert len(post_process_calls) == 1
    assert post_process_calls[0][2] == (0, 3)
    assert counter.decrement(key, "batch-image-task", 0) == (0, False)


def _resolve(payload, context, observed):
    observed.append(
        ("resolve", payload["image_url"], (context.retry.retried, context.retry.max_retry))
    )
    return "vision-model", {"model_id": "vision-v1"}


def test_registration_maps_malformed_payload_to_handler_error():
    executor = SyncTaskExecutor(sleeper=lambda _seconds: None)
    entered = Event()
    errors = []

    def final_failure(_context, _task, error):
        errors.append(error)
        entered.set()

    executor.set_final_failure_hook(final_failure)
    register_image_multimodal_task(
        executor,
        ImageMultimodalTaskDependencies(
            counter=MultimodalPendingCounter(),
            resolve_vlm=lambda *_args: pytest.fail("invalid payload must not resolve model"),
            process_image=lambda *_args: pytest.fail("invalid payload must not process image"),
        ),
    )
    executor.enqueue(
        Task(TYPE_IMAGE_MULTIMODAL, b"{"),
        TaskOptions(max_retry=0),
    )
    assert entered.wait(2)
    assert isinstance(errors[0], ValueError)
    assert "unmarshal image multimodal payload" in str(errors[0])
