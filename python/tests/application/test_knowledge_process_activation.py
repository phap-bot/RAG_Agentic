from datetime import datetime, timezone

import pytest

from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseNotFoundError,
    KnowledgeNotFoundError,
    RetryMetadata,
    SkipRetryError,
)
from rag_agentic.application.knowledge_process_activation import (
    ActivationAction,
    KnowledgeTaskWriteScope,
    activate_document_processing,
)
from rag_agentic.application.knowledge_process_entry import prepare_document_process_entry


class TenantRepository:
    def get_tenant_by_id(self, tenant_id):
        return {"id": tenant_id}


class KnowledgeRepository:
    def __init__(
        self,
        knowledge,
        *,
        reads=None,
        read_error=None,
        read_error_after=None,
        update_error=None,
    ):
        self.knowledge = knowledge
        self.reads = list(reads) if reads is not None else [knowledge]
        self.read_error = read_error
        self.read_error_after = read_error_after
        self.update_error = update_error
        self.get_calls = []
        self.updates = []

    def get_knowledge_by_id(self, tenant_id, knowledge_id):
        self.get_calls.append((tenant_id, knowledge_id))
        if self.read_error is not None and (
            self.read_error_after is None
            or len(self.get_calls) > self.read_error_after
        ):
            raise self.read_error
        if len(self.reads) > 1:
            return self.reads.pop(0)
        return self.reads[0] if self.reads else None

    def update_knowledge(self, knowledge):
        self.updates.append(knowledge.copy())
        if self.update_error is not None:
            raise self.update_error


class KnowledgeBaseRepository:
    def __init__(self, knowledge_base=None, error=None):
        self.knowledge_base = knowledge_base
        self.error = error
        self.calls = []

    def get_knowledge_base_by_id(self, knowledge_base_id):
        self.calls.append(knowledge_base_id)
        if self.error:
            raise self.error
        return self.knowledge_base


def _knowledge(**fields):
    return {
        "id": "knowledge-1",
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "file_path": "source/original.md",
        "parse_status": "pending",
        "error_message": "old error",
        "metadata": {},
        **fields,
    }


def _entry(knowledge=None, *, file_path="source/original.md"):
    raw = {
        "tenant_id": 7,
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "file_path": file_path,
    }
    return prepare_document_process_entry(
        __import__("json").dumps(raw),
        retry=RetryMetadata(0, 3),
        tenant_repository=TenantRepository(),
        knowledge_repository=EntryRepository(knowledge or _knowledge()),
    )


class EntryRepository:
    def __init__(self, knowledge):
        self.knowledge = knowledge

    def get_knowledge_by_id(self, tenant_id, knowledge_id):
        return self.knowledge


def _activate(entry=None, *, knowledge=None, kb=None, **repo_options):
    row = knowledge or _knowledge()
    repository = KnowledgeRepository(row, **repo_options)
    kb_repository = KnowledgeBaseRepository(
        kb or {"id": "kb-1", "tenant_id": 7}
    )
    result = activate_document_processing(
        entry or _entry(row),
        knowledge_base_repository=kb_repository,
        knowledge_repository=repository,
        now=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    return result, repository, kb_repository


def test_activation_marks_processing_and_returns_single_kb_write_scope():
    row = _knowledge()
    result, repository, kb_repository = _activate(knowledge=row)

    assert result.action is ActivationAction.READY
    assert result.write_scope == KnowledgeTaskWriteScope(7, "kb-1")
    assert row["parse_status"] == "processing"
    assert row["error_message"] == ""
    assert row["updated_at"] == datetime(2026, 1, 2, tzinfo=timezone.utc)
    assert repository.updates[0]["parse_status"] == "processing"
    assert kb_repository.calls == ["kb-1"]


@pytest.mark.parametrize("kb", [None, {"id": "other", "tenant_id": 7}, {"id": "kb-1", "tenant_id": 8}])
def test_wrong_or_missing_kb_owner_is_permanent_and_does_not_write(kb):
    row = _knowledge()
    repository = KnowledgeRepository(row)
    with pytest.raises(SkipRetryError, match="KB owner changed"):
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(kb),
            knowledge_repository=repository,
        )
    assert repository.updates == []


def test_task_write_scope_cannot_be_reused_for_another_tenant_or_kb():
    scope = KnowledgeTaskWriteScope(7, "kb-1")
    scope.require_write(7, "kb-1")
    with pytest.raises(SkipRetryError, match="invalid processing scope"):
        scope.require_write(8, "kb-1")
    with pytest.raises(SkipRetryError, match="invalid processing scope"):
        scope.require_write(7, "kb-2")


def test_deleted_kb_settles_knowledge_as_failed_and_acknowledgeable():
    row = _knowledge()
    repository = KnowledgeRepository(row)
    result = activate_document_processing(
        _entry(row),
        knowledge_base_repository=KnowledgeBaseRepository(
            error=KnowledgeBaseNotFoundError("removed")
        ),
        knowledge_repository=repository,
        now=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )

    assert result.action is ActivationAction.KNOWLEDGE_BASE_MISSING
    assert row["parse_status"] == "failed"
    assert row["error_message"] == "failed to get knowledge base: removed"
    assert len(repository.updates) == 1


def test_deleted_kb_settle_write_failure_is_retryable():
    row = _knowledge()
    error = OSError("database read-only")
    with pytest.raises(RuntimeError, match="mark knowledge knowledge-1 failed") as raised:
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(
                error=KnowledgeBaseNotFoundError("removed")
            ),
            knowledge_repository=KnowledgeRepository(row, update_error=error),
        )
    assert raised.value.__cause__ is error


def test_transient_kb_read_error_is_retryable_without_mutation():
    row = _knowledge()
    error = OSError("connection reset")
    with pytest.raises(RuntimeError, match="read knowledge base kb-1") as raised:
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(error=error),
            knowledge_repository=KnowledgeRepository(row),
        )
    assert raised.value.__cause__ is error
    assert row["parse_status"] == "pending"


@pytest.mark.parametrize("status", ["cancelled", "deleting"])
def test_last_moment_abort_acknowledges_without_writing(status):
    row = _knowledge()
    current = _knowledge(parse_status=status)
    result, repository, _kb = _activate(
        knowledge=row, reads=[current]
    )
    assert result.action is ActivationAction.KNOWLEDGE_ABORTED
    assert repository.updates == []
    assert row["parse_status"] == "pending"


def test_missing_row_during_abort_check_is_treated_as_deleting():
    row = _knowledge()
    result, repository, _kb = _activate(knowledge=row, reads=[None])
    assert result.action is ActivationAction.KNOWLEDGE_ABORTED
    assert repository.updates == []


def test_not_found_exception_during_abort_check_is_treated_as_deleting():
    row = _knowledge()
    repository = KnowledgeRepository(row, read_error=KnowledgeNotFoundError("deleted"))
    result = activate_document_processing(
        _entry(row),
        knowledge_base_repository=KnowledgeBaseRepository(
            {"id": "kb-1", "tenant_id": 7}
        ),
        knowledge_repository=repository,
    )
    assert result.action is ActivationAction.KNOWLEDGE_ABORTED
    assert repository.updates == []


def test_abort_read_error_retries_and_never_overwrites_cancel():
    row = _knowledge()
    error = OSError("connection reset")
    repository = KnowledgeRepository(row, read_error=error)
    with pytest.raises(RuntimeError, match="abort check could not read"):
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(
                {"id": "kb-1", "tenant_id": 7}
            ),
            knowledge_repository=repository,
        )
    assert repository.updates == []


def test_cancelled_worker_abort_read_retries_as_interrupted():
    row = _knowledge()
    repository = KnowledgeRepository(row, read_error=OSError("closed"))
    with pytest.raises(RuntimeError, match="interrupted"):
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(
                {"id": "kb-1", "tenant_id": 7}
            ),
            knowledge_repository=repository,
            is_cancelled=lambda: True,
        )
    assert repository.updates == []


def test_payload_source_mismatch_skips_without_reread_or_write():
    row = _knowledge()
    result, repository, _kb = _activate(
        _entry(row, file_path="source/old.md"), knowledge=row
    )
    assert result.action is ActivationAction.SOURCE_REPLACED
    assert repository.get_calls == [(7, "knowledge-1")]
    assert repository.updates == []


def test_source_replacement_before_marking_skips_stale_task():
    row = _knowledge()
    replaced = _knowledge(file_path="source/replacement.md")
    result, repository, _kb = _activate(knowledge=row, reads=[_knowledge(), replaced])
    assert result.action is ActivationAction.SOURCE_REPLACED
    assert repository.updates == []


def test_source_replacement_during_update_fence_skips_write():
    row = _knowledge()
    original = _knowledge()
    replaced = _knowledge(file_path="source/replacement.md")
    result, repository, _kb = _activate(
        knowledge=row, reads=[original, original, replaced]
    )
    assert result.action is ActivationAction.SOURCE_REPLACED
    assert repository.updates == []


def test_source_replacement_after_update_returns_stale_action():
    row = _knowledge()
    original = _knowledge()
    replaced = _knowledge(file_path="source/replacement.md")
    result, repository, _kb = _activate(
        knowledge=row,
        reads=[original, original, original, replaced],
    )
    assert result.action is ActivationAction.SOURCE_REPLACED
    assert len(repository.updates) == 1
    assert repository.updates[0]["parse_status"] == "processing"


def test_source_reread_errors_follow_go_and_allow_processing():
    row = _knowledge()
    repository = KnowledgeRepository(
        row,
        read_error=OSError("temporary read failure"),
        read_error_after=1,
    )
    result = activate_document_processing(
        _entry(row),
        knowledge_base_repository=KnowledgeBaseRepository(
            {"id": "kb-1", "tenant_id": 7}
        ),
        knowledge_repository=repository,
    )
    assert result.action is ActivationAction.READY
    assert len(repository.updates) == 1


def test_processing_update_failure_retries():
    row = _knowledge()
    error = OSError("write failed")
    repository = KnowledgeRepository(row, update_error=error)
    with pytest.raises(RuntimeError, match="mark knowledge knowledge-1 processing") as raised:
        activate_document_processing(
            _entry(row),
            knowledge_base_repository=KnowledgeBaseRepository(
                {"id": "kb-1", "tenant_id": 7}
            ),
            knowledge_repository=repository,
        )
    assert raised.value.__cause__ is error
