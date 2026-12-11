import json

import pytest

from rag_agentic.application.image_multimodal_handler import handle_image_multimodal_task
from rag_agentic.application.image_task_lifecycle import (
    KnowledgeNotFoundError,
    SkipRetryError,
)
from rag_agentic.application.multimodal_pending import MultimodalPendingCounter
from rag_agentic.models.http_transport import HTTPError


PAYLOAD = {
    "tenant_id": 7,
    "knowledge_id": "knowledge-1",
    "knowledge_base_id": "kb-1",
    "chunk_id": "parent-1",
    "image_url": "local://image.png",
    "counter_batch": "batch-1",
    "language": "vi-VN",
    "attempt": 3,
}


class Enqueuer:
    def __init__(self):
        self.tasks = []

    def enqueue(self, task):
        self.tasks.append(task)


class KnowledgeRepository:
    def __init__(self, row=None, error=None):
        self.row, self.error = row, error

    def get_knowledge_by_id_only(self, _knowledge_id):
        if self.error:
            raise self.error
        return self.row


class KnowledgeBaseRepository:
    def get_knowledge_base_by_id_only(self, _knowledge_base_id):
        return {"id": "kb-1"}


def setup_counter():
    counter = MultimodalPendingCounter()
    counter.seed("multimodal:pending:knowledge-1", "batch-1", 1)
    return counter


def test_success_resolves_processes_and_finalizes_once():
    enqueuer = Enqueuer()
    calls = []
    result = handle_image_multimodal_task(
        json.dumps(PAYLOAD),
        counter=setup_counter(),
        enqueuer=enqueuer,
        post_process_task_factory=lambda payload: payload,
        resolve_vlm=lambda payload: ("model", {"model_id": "vision-1"}),
        process_image=lambda payload, model, config, output: calls.append(
            (payload, model, config, output)
        ),
        trace_context=None,
    )
    assert result["vlm_model_id"] == "vision-1"
    assert calls[0][1:3] == ("model", {"model_id": "vision-1"})
    assert enqueuer.tasks == [
        {
            "tenant_id": 7,
            "knowledge_id": "knowledge-1",
            "knowledge_base_id": "kb-1",
            "language": "vi-VN",
            "attempt": 3,
        }
    ]


def test_intermediate_error_does_not_decrement_retrying_image():
    counter = setup_counter()
    enqueuer = Enqueuer()
    error = ConnectionError("temporary VLM outage")
    with pytest.raises(ConnectionError) as caught:
        handle_image_multimodal_task(
            PAYLOAD,
            counter=counter,
            enqueuer=enqueuer,
            post_process_task_factory=dict,
            resolve_vlm=lambda _payload: ("model", {}),
            process_image=lambda *_args: (_ for _ in ()).throw(error),
            native_retry_count=1,
            native_max_retry=5,
        )
    assert caught.value is error
    assert counter.decrement("multimodal:pending:knowledge-1", "batch-1")[0] == 0
    assert not enqueuer.tasks


def test_final_retry_and_permanent_failure_finalize():
    for error, retry_data in (
        (ConnectionError("last try"), {"native_retry_count": 5, "native_max_retry": 5}),
        (HTTPError(401, "invalid model key", {}), {}),
    ):
        counter, enqueuer = setup_counter(), Enqueuer()
        with pytest.raises(Exception):
            handle_image_multimodal_task(
                PAYLOAD,
                counter=counter,
                enqueuer=enqueuer,
                post_process_task_factory=dict,
                resolve_vlm=lambda _payload: ("model", {}),
                process_image=lambda *_args, exc=error: (_ for _ in ()).throw(exc),
                **retry_data,
            )
        assert len(enqueuer.tasks) == 1


def test_orphan_is_counted_without_resolving_or_calling_vlm():
    enqueuer = Enqueuer()
    knowledge = KnowledgeRepository(error=KnowledgeNotFoundError("deleted"))
    result = handle_image_multimodal_task(
        PAYLOAD,
        counter=setup_counter(),
        enqueuer=enqueuer,
        post_process_task_factory=dict,
        knowledge_repository=knowledge,
        knowledge_base_repository=KnowledgeBaseRepository(),
        resolve_vlm=lambda _payload: pytest.fail("orphan must not resolve a model"),
        process_image=lambda *_args: pytest.fail("orphan must not process image"),
    )
    assert result is None
    assert len(enqueuer.tasks) == 1


def test_superseded_attempt_is_dropped_without_touching_counter():
    counter = setup_counter()
    assert handle_image_multimodal_task(
        PAYLOAD,
        counter=counter,
        enqueuer=Enqueuer(),
        post_process_task_factory=dict,
        is_superseded=lambda payload: payload["attempt"] == 3,
        resolve_vlm=lambda _payload: pytest.fail("superseded attempt was processed"),
        process_image=lambda *_args: None,
    ) is None
    assert counter.decrement("multimodal:pending:knowledge-1", "batch-1")[0] == 0


def test_unmarshal_errors_and_permanent_process_errors_are_reported():
    with pytest.raises(ValueError, match="unmarshal image multimodal payload"):
        handle_image_multimodal_task(
            "{", counter=setup_counter(), enqueuer=None,
            post_process_task_factory=dict, resolve_vlm=lambda _payload: None,
            process_image=lambda *_args: None,
        )

    with pytest.raises(SkipRetryError):
        handle_image_multimodal_task(
            PAYLOAD, counter=setup_counter(), enqueuer=None,
            post_process_task_factory=dict, resolve_vlm=lambda _payload: ("model", {}),
            process_image=lambda *_args: (_ for _ in ()).throw(
                HTTPError(401, "bad request", {})
            ),
        )
