import logging

import pytest

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeNotFoundError,
    RetryMetadata,
    SkipRetryError,
)
from rag_agentic.application.knowledge_process_entry import (
    EntryAction,
    prepare_document_process_entry,
)
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.application.knowledge_post_process_state import PARSE_STATUS_CANCELLED


class TenantRepository:
    def __init__(self, tenant=None, error=None):
        self.tenant = tenant
        self.error = error
        self.calls = []

    def get_tenant_by_id(self, tenant_id):
        self.calls.append(tenant_id)
        if self.error:
            raise self.error
        return self.tenant


class KnowledgeRepository:
    def __init__(self, knowledge=None, error=None):
        self.knowledge = knowledge
        self.error = error
        self.calls = []

    def get_knowledge_by_id(self, tenant_id, knowledge_id):
        self.calls.append((tenant_id, knowledge_id))
        if self.error:
            raise self.error
        return self.knowledge


def _payload(**fields):
    defaults = {
        "request_id": "request-1",
        "tenant_id": 7,
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "attempt": 2,
        "language": "vi-VN",
    }
    defaults.update(fields)
    return DocumentProcessPayload(**defaults).to_json()


def _knowledge(**fields):
    return {
        "id": "knowledge-1",
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "parse_status": "pending",
        "error_message": "",
        "metadata": {},
        **fields,
    }


def _run(payload=None, *, knowledge=None, tenant_error=None, knowledge_error=None, retry=None, latest=None):
    tenants = TenantRepository(tenant={"id": 7}, error=tenant_error)
    knowledge_repository = KnowledgeRepository(
        knowledge=knowledge or _knowledge(), error=knowledge_error
    )
    result = prepare_document_process_entry(
        _payload() if payload is None else payload,
        retry=retry or RetryMetadata(0, 3),
        tenant_repository=tenants,
        knowledge_repository=knowledge_repository,
        latest_attempt=latest,
    )
    return result, tenants, knowledge_repository


def test_invalid_payload_is_acked_without_repository_reads(caplog):
    tenants = TenantRepository(tenant={"id": 7})
    knowledge = KnowledgeRepository(knowledge=_knowledge())

    with caplog.at_level(logging.ERROR):
        result = prepare_document_process_entry(
            b"{bad json",
            retry=RetryMetadata(3, 3),
            tenant_repository=tenants,
            knowledge_repository=knowledge,
        )

    assert result.action is EntryAction.INVALID_PAYLOAD
    assert result.is_last_retry
    assert tenants.calls == []
    assert knowledge.calls == []
    assert "failed to unmarshal document process task payload" in caplog.text


def test_entry_loads_scoped_rows_and_carries_retry_context():
    row = _knowledge()
    result, tenants, knowledge = _run(
        knowledge=row, retry=RetryMetadata(2, 2)
    )

    assert result.action is EntryAction.READY
    assert result.payload.language == "vi-VN"
    assert result.tenant == {"id": 7}
    assert result.knowledge is row
    assert result.retry == RetryMetadata(2, 2)
    assert result.is_last_retry
    assert tenants.calls == [7]
    assert knowledge.calls == [(7, "knowledge-1")]


def test_missing_tenant_is_preserved_and_missing_knowledge_is_acked():
    result, tenants, knowledge = _run(knowledge=None)
    assert result.action is EntryAction.READY
    assert result.tenant == {"id": 7}
    assert tenants.calls == [7]
    assert knowledge.calls == [(7, "knowledge-1")]

    missing_repo = KnowledgeRepository(knowledge=None)
    result = prepare_document_process_entry(
        _payload(),
        retry=RetryMetadata(0, 3),
        tenant_repository=TenantRepository(tenant=None),
        knowledge_repository=missing_repo,
    )
    assert result.action is EntryAction.KNOWLEDGE_MISSING
    assert result.tenant is None


def test_missing_knowledge_exception_is_acked():
    result, _tenants, repository = _run(
        knowledge_error=KnowledgeNotFoundError("gone")
    )
    assert result.action is EntryAction.KNOWLEDGE_MISSING
    assert repository.calls == [(7, "knowledge-1")]


@pytest.mark.parametrize("which", ["tenant", "knowledge"])
def test_repository_errors_are_wrapped_for_retry(which):
    error = OSError("database unavailable")
    kwargs = {f"{which}_error": error}
    with pytest.raises(RuntimeError, match=f"get {which}") as raised:
        _run(**kwargs)
    assert raised.value.__cause__ is error


def test_binding_guard_runs_before_status_or_next_stage():
    with pytest.raises(SkipRetryError, match="binding changed"):
        _run(knowledge=_knowledge(tenant_id=8))


def test_superseded_attempt_is_acked_without_entering_pipeline():
    latest_calls = []

    def latest(knowledge_id):
        latest_calls.append(knowledge_id)
        return 3

    result, _tenants, _knowledge = _run(latest=latest)
    assert result.action is EntryAction.ATTEMPT_SUPERSEDED
    assert latest_calls == ["knowledge-1"]


@pytest.mark.parametrize("status", ["deleting", PARSE_STATUS_CANCELLED])
def test_aborted_knowledge_is_acked(status):
    result, _tenants, _knowledge_repository = _run(
        knowledge=_knowledge(parse_status=status)
    )
    assert result.action is EntryAction.KNOWLEDGE_ABORTED


def test_completed_knowledge_is_acked_but_failed_knowledge_can_retry(caplog):
    result, _tenants, _repository = _run(
        knowledge=_knowledge(parse_status="completed")
    )
    assert result.action is EntryAction.ALREADY_COMPLETED

    with caplog.at_level(logging.WARNING):
        result, _tenants, _repository = _run(
            knowledge=_knowledge(parse_status="failed", error_message="old failure")
        )
    assert result.action is EntryAction.READY
    assert "previously failed" in caplog.text
    assert "old failure" in caplog.text
    assert "Unexpected parse status: failed" in caplog.text


def test_unknown_and_finalizing_statuses_continue_with_warning(caplog):
    with caplog.at_level(logging.WARNING):
        result, _tenants, _repository = _run(
            knowledge=_knowledge(parse_status="finalizing")
        )
    assert result.action is EntryAction.READY
    assert "Unexpected parse status: finalizing" in caplog.text
