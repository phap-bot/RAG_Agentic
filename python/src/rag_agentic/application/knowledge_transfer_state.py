"""Validation for durable knowledge-transfer metadata read by workers."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from rag_agentic.application.image_task_lifecycle import SkipRetryError

TRANSFER_METADATA_KEY = "_knowledge_transfer"
TRANSFER_OPERATION_MOVE = "move"
TRANSFER_PHASE_MOVING = "moving"


def validate_processing_knowledge(
    knowledge: Mapping[str, Any], _payload: Mapping[str, Any]
) -> None:
    """Reject malformed or actively moving rows before post-process writes.

    Go normalizes ``reparse_pending`` to ``done`` in memory because its legacy
    pipeline later writes the whole knowledge row. The Python post-process
    repository only performs column-scoped updates, so it must preserve the
    checkpoint as-is and only enforce the same active-move fence.
    """
    metadata = _mapping(knowledge.get("metadata"))
    if knowledge.get("metadata") is not None and metadata is None:
        raise SkipRetryError("invalid processing metadata")
    if metadata is None:
        return
    raw_state = metadata.get(TRANSFER_METADATA_KEY)
    if raw_state is None:
        return
    state = _mapping(raw_state)
    if state is None:
        raise SkipRetryError("invalid knowledge transfer metadata")
    operation = state.get("operation", "")
    phase = state.get("phase", "")
    if not isinstance(operation, str) or not isinstance(phase, str):
        raise SkipRetryError("invalid knowledge transfer metadata")
    if operation == TRANSFER_OPERATION_MOVE and phase == TRANSFER_PHASE_MOVING:
        raise SkipRetryError("knowledge is being moved")


def _mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, (str, bytes)):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        return decoded if isinstance(decoded, Mapping) else None
    return None


__all__ = [
    "TRANSFER_METADATA_KEY",
    "TRANSFER_OPERATION_MOVE",
    "TRANSFER_PHASE_MOVING",
    "validate_processing_knowledge",
]
