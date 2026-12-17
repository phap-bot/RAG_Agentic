import json

import pytest

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.application.knowledge_process_guards import (
    ProcessingGate,
    document_attempt_superseded,
    document_processing_gate,
    validate_document_processing_binding,
)
from rag_agentic.application.knowledge_transfer_state import TRANSFER_METADATA_KEY


def _knowledge(**fields):
    return {
        "id": "knowledge-1",
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "metadata": {"origin": "upload"},
        **fields,
    }


@pytest.mark.parametrize(
    "knowledge,tenant_id,kb_id,knowledge_id",
    [
        (None, 7, "kb-1", "knowledge-1"),
        (_knowledge(), 0, "kb-1", "knowledge-1"),
        (_knowledge(), 7, "", "knowledge-1"),
        (_knowledge(), 7, "kb-1", "other"),
        (_knowledge(tenant_id=8), 7, "kb-1", "knowledge-1"),
        (_knowledge(knowledge_base_id="kb-2"), 7, "kb-1", "knowledge-1"),
    ],
)
def test_binding_mismatch_is_a_permanent_task_rejection(
    knowledge, tenant_id, kb_id, knowledge_id
):
    with pytest.raises(SkipRetryError, match="binding changed"):
        validate_document_processing_binding(
            knowledge,
            tenant_id=tenant_id,
            knowledge_base_id=kb_id,
            knowledge_id=knowledge_id,
        )


def test_active_move_blocks_processing():
    row = _knowledge(
        metadata={
            TRANSFER_METADATA_KEY: {
                "operation": "move",
                "phase": "moving",
                "target_kb": "kb-2",
            }
        }
    )

    with pytest.raises(SkipRetryError, match="knowledge is being moved"):
        validate_document_processing_binding(
            row,
            tenant_id=7,
            knowledge_base_id="kb-1",
            knowledge_id="knowledge-1",
        )


def test_destination_reparse_acknowledges_move_before_full_row_write():
    original = {
        "task_id": "move-1",
        "operation": "move",
        "source_kb": "kb-1",
        "target_kb": "kb-2",
        "source_id": "knowledge-1",
        "mode": "reparse",
        "phase": "reparse_pending",
        "future_extension": True,
    }
    row = _knowledge(
        knowledge_base_id="kb-2",
        metadata={"origin": "upload", TRANSFER_METADATA_KEY: original},
    )

    validate_document_processing_binding(
        row,
        tenant_id=7,
        knowledge_base_id="kb-2",
        knowledge_id="knowledge-1",
    )

    assert row["metadata"]["origin"] == "upload"
    normalized = row["metadata"][TRANSFER_METADATA_KEY]
    assert normalized["phase"] == "done"
    assert normalized["task_id"] == "move-1"
    assert "future_extension" not in normalized
    assert original["phase"] == "reparse_pending"


def test_reparse_checkpoint_for_another_kb_is_not_acknowledged():
    row = _knowledge(
        metadata={
            TRANSFER_METADATA_KEY: {
                "operation": "move",
                "phase": "reparse_pending",
                "target_kb": "kb-2",
            }
        }
    )

    validate_document_processing_binding(
        row,
        tenant_id=7,
        knowledge_base_id="kb-1",
        knowledge_id="knowledge-1",
    )

    assert row["metadata"][TRANSFER_METADATA_KEY]["phase"] == "reparse_pending"


@pytest.mark.parametrize("metadata", ["not-json", {TRANSFER_METADATA_KEY: {"phase": 3}}])
def test_malformed_transfer_metadata_is_rejected(metadata):
    with pytest.raises(SkipRetryError, match="invalid processing metadata"):
        validate_document_processing_binding(
            _knowledge(metadata=metadata),
            tenant_id=7,
            knowledge_base_id="kb-1",
            knowledge_id="knowledge-1",
        )


def test_json_encoded_reparse_metadata_is_updated_in_original_representation():
    metadata = {
        TRANSFER_METADATA_KEY: {
            "operation": "move",
            "phase": "reparse_pending",
            "target_kb": "kb-1",
        }
    }
    row = _knowledge(metadata=json.dumps(metadata).encode())

    validate_document_processing_binding(
        row,
        tenant_id=7,
        knowledge_base_id="kb-1",
        knowledge_id="knowledge-1",
    )

    assert isinstance(row["metadata"], bytes)
    assert json.loads(row["metadata"])[TRANSFER_METADATA_KEY]["phase"] == "done"


def test_json_null_metadata_is_treated_as_an_empty_go_metadata_map():
    validate_document_processing_binding(
        _knowledge(metadata="null"),
        tenant_id=7,
        knowledge_base_id="kb-1",
        knowledge_id="knowledge-1",
    )


def test_boolean_tenant_id_is_not_accepted_as_integer_scope():
    row = _knowledge(tenant_id=True)
    with pytest.raises(SkipRetryError, match="binding changed"):
        validate_document_processing_binding(
            row,
            tenant_id=True,
            knowledge_base_id="kb-1",
            knowledge_id="knowledge-1",
        )


@pytest.mark.parametrize(
    "status,expected",
    [
        ("deleting", ProcessingGate.ABORTED),
        ("cancelled", ProcessingGate.ABORTED),
        ("completed", ProcessingGate.ALREADY_COMPLETED),
        ("failed", ProcessingGate.CONTINUE),
        ("legacy-unknown", ProcessingGate.CONTINUE),
    ],
)
def test_processing_gate_preserves_retry_and_idempotency_rules(status, expected):
    assert document_processing_gate(status) is expected


def test_attempt_supersession_uses_strictly_newer_attempts():
    calls = []

    def latest(knowledge_id):
        calls.append(knowledge_id)
        return 4

    assert document_attempt_superseded("knowledge-1", 3, latest)
    assert not document_attempt_superseded("knowledge-1", 4, latest)
    assert not document_attempt_superseded("knowledge-1", 0, latest)
    assert not document_attempt_superseded("", 2, latest)
    assert calls == ["knowledge-1", "knowledge-1"]
