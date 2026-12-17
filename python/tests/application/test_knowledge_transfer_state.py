import pytest

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.application.knowledge_transfer_state import (
    validate_processing_knowledge,
)


@pytest.mark.parametrize(
    "state",
    [
        {"operation": "move", "phase": "moving"},
        {"operation": "move", "phase": "moving", "target_kb": "kb-b"},
    ],
)
def test_active_move_is_a_permanent_processing_rejection(state):
    with pytest.raises(SkipRetryError, match="being moved"):
        validate_processing_knowledge(
            {"metadata": {"_knowledge_transfer": state}}, {}
        )


@pytest.mark.parametrize(
    "state",
    [
        {"operation": "move", "phase": "reparse_pending", "target_kb": "kb-b"},
        {"operation": "move", "phase": "done"},
        {"operation": "clone", "phase": "moving"},
        {"operation": "unknown", "phase": "moving"},
    ],
)
def test_non_active_move_checkpoints_remain_processable(state):
    validate_processing_knowledge(
        {"metadata": {"_knowledge_transfer": state}}, {}
    )


@pytest.mark.parametrize(
    "metadata",
    [
        "not-json",
        {"_knowledge_transfer": "not-json"},
        {"_knowledge_transfer": {"operation": 3, "phase": "moving"}},
    ],
)
def test_malformed_transfer_metadata_is_not_silently_accepted(metadata):
    with pytest.raises(SkipRetryError, match="invalid"):
        validate_processing_knowledge({"metadata": metadata}, {})


def test_missing_transfer_metadata_is_valid():
    validate_processing_knowledge({"metadata": {"origin": "upload"}}, {})
