import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from rag_agentic.application.image_task_lifecycle import RetryMetadata
from rag_agentic.application.knowledge_process_activation import ActivationAction
from rag_agentic.application.knowledge_process_entry import EntryAction
from rag_agentic.application.knowledge_process_worker import (
    DocumentProcessDependencies,
    handle_document_process_task,
)


class TenantRepository:
    def get_tenant_by_id(self, tenant_id):
        return {"id": tenant_id}


class KnowledgeRepository:
    def __init__(self, row):
        self.row = row
        self.updates = []

    def get_knowledge_by_id(self, tenant_id, knowledge_id):
        if self.row["tenant_id"] != tenant_id or self.row["id"] != knowledge_id:
            return None
        return self.row

    def update_knowledge(self, knowledge):
        self.updates.append(knowledge.copy())


class KnowledgeBaseRepository:
    def __init__(self):
        self.row = {"id": "kb-1", "tenant_id": 7}
        self.calls = []

    def get_knowledge_base_by_id(self, knowledge_base_id):
        self.calls.append(knowledge_base_id)
        return self.row


def _payload(**values):
    fields = {
        "tenant_id": 7,
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "attempt": 2,
    }
    fields.update(values)
    return json.dumps(fields).encode()


def _dependencies(*, latest_attempt=None, process_source=None, ingest_source=None):
    knowledge = {
        "id": "knowledge-1",
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "file_path": "source.md",
        "parse_status": "pending",
        "metadata": {},
    }
    events = []

    def prepare(entry, activation, config, cancellation):
        events.append(("prepare", entry, activation, config, cancellation))
        return SimpleNamespace(payload=entry.payload, kind="passages")

    def ingest(source, activation, config, cancellation):
        events.append(("ingest", source, activation, config, cancellation))
        return "indexed"

    dependencies = DocumentProcessDependencies(
        tenant_repository=TenantRepository(),
        knowledge_repository=KnowledgeRepository(knowledge),
        knowledge_base_repository=KnowledgeBaseRepository(),
        process_source=process_source or prepare,
        ingest_source=ingest_source or ingest,
        latest_attempt=latest_attempt,
    )
    return dependencies, knowledge, events


def test_worker_runs_guards_activation_prepare_and_ingest_in_order():
    dependencies, knowledge, events = _dependencies(latest_attempt=lambda _id: 2)
    cancellation = Event()

    result = handle_document_process_task(
        _payload(),
        retry=RetryMetadata(1, 3),
        cancellation_event=cancellation,
        dependencies=dependencies,
    )

    assert result.action == "processed"
    assert result.ingest_result == "indexed"
    assert [event[0] for event in events] == ["prepare", "ingest"]
    assert events[0][2].action is ActivationAction.READY
    assert events[0][2].knowledge_base == {"id": "kb-1", "tenant_id": 7}
    assert events[0][3].chunking_config is not None
    assert events[0][4] is cancellation
    assert events[1][1] is result.source
    assert knowledge["parse_status"] == "processing"
    assert len(dependencies.knowledge_base_repository.calls) == 1


def test_worker_acknowledges_invalid_payload_without_running_pipeline():
    dependencies, _knowledge, events = _dependencies()

    result = handle_document_process_task(
        b"{bad json",
        retry=RetryMetadata(0, 3),
        cancellation_event=Event(),
        dependencies=dependencies,
    )

    assert result.action == EntryAction.INVALID_PAYLOAD.value
    assert events == []
    assert dependencies.knowledge_base_repository.calls == []


def test_worker_acknowledges_superseded_attempt_without_activation():
    dependencies, knowledge, events = _dependencies(latest_attempt=lambda _id: 3)

    result = handle_document_process_task(
        _payload(),
        retry=RetryMetadata(0, 3),
        cancellation_event=Event(),
        dependencies=dependencies,
    )

    assert result.action == EntryAction.ATTEMPT_SUPERSEDED.value
    assert events == []
    assert knowledge["parse_status"] == "pending"
    assert dependencies.knowledge_base_repository.calls == []


def test_processing_failure_propagates_for_executor_retry():
    error = RuntimeError("parser unavailable")

    def prepare(*_args):
        raise error

    dependencies, knowledge, events = _dependencies(process_source=prepare)

    with pytest.raises(RuntimeError, match="parser unavailable") as raised:
        handle_document_process_task(
            _payload(),
            retry=RetryMetadata(0, 3),
            cancellation_event=Event(),
            dependencies=dependencies,
        )

    assert raised.value is error
    assert knowledge["parse_status"] == "processing"
    assert [event[0] for event in events] == []


def test_final_processing_failure_is_settled_then_original_error_propagates():
    error = RuntimeError("parser unavailable")
    settled = []
    dependencies, _knowledge, _events = _dependencies(
        process_source=lambda *_args: (_ for _ in ()).throw(error)
    )
    dependencies = replace(
        dependencies,
        settle_final_failure=lambda entry, activation, failure: settled.append(
            (entry.payload.knowledge_id, activation.action, failure)
        ),
    )

    with pytest.raises(RuntimeError, match="parser unavailable") as raised:
        handle_document_process_task(
            _payload(),
            retry=RetryMetadata(3, 3),
            cancellation_event=Event(),
            dependencies=dependencies,
        )

    assert raised.value is error
    assert settled == [("knowledge-1", ActivationAction.READY, error)]


def test_cancelled_attempt_does_not_start_source_preparation():
    dependencies, knowledge, events = _dependencies()
    cancellation = Event()
    cancellation.set()

    with pytest.raises(RuntimeError, match="cancelled before source preparation"):
        handle_document_process_task(
            _payload(),
            retry=RetryMetadata(0, 3),
            cancellation_event=cancellation,
            dependencies=dependencies,
        )

    assert knowledge["parse_status"] == "processing"
    assert events == []

