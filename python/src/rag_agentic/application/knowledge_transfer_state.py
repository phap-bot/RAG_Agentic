"""Validation for durable knowledge-transfer metadata read by workers."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
import json
from typing import Any

from rag_agentic.application.image_task_lifecycle import SkipRetryError

TRANSFER_METADATA_KEY = "_knowledge_transfer"
TRANSFER_OPERATION_MOVE = "move"
TRANSFER_PHASE_MOVING = "moving"
TRANSFER_PHASE_REPARSE_PENDING = "reparse_pending"
TRANSFER_PHASE_DONE = "done"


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


def validate_document_processing_transfer_state(
    knowledge: MutableMapping[str, Any], knowledge_base_id: str
) -> None:
    """Fence active moves and acknowledge an inline move reparse checkpoint.

    The document worker writes the full knowledge row later in its pipeline.
    When it is the destination reparse, normalize ``reparse_pending`` to
    ``done`` first so that full-row persistence cannot roll the move backward.
    Post-process workers keep using :func:`validate_processing_knowledge`,
    because their repository performs column-scoped updates.
    """
    raw_metadata = knowledge.get("metadata")
    metadata = _document_metadata_mapping(raw_metadata)
    if raw_metadata is not None and metadata is None:
        raise SkipRetryError("invalid processing metadata")
    if metadata is None:
        return

    if TRANSFER_METADATA_KEY not in metadata:
        return
    raw_state = metadata[TRANSFER_METADATA_KEY]
    if raw_state is None:
        state: Mapping[str, Any] = {}
    else:
        state = _mapping(raw_state)
        if state is None:
            raise SkipRetryError("invalid knowledge transfer metadata")
    _validate_transfer_state_fields(state)
    if state.get("operation", "") != TRANSFER_OPERATION_MOVE:
        return
    phase = state.get("phase", "")
    if phase == TRANSFER_PHASE_MOVING:
        raise SkipRetryError("knowledge is being moved")
    if (
        phase != TRANSFER_PHASE_REPARSE_PENDING
        or state.get("target_kb", "") != knowledge_base_id
    ):
        return

    updated_state = {
        "task_id": state.get("task_id", ""),
        "operation": state.get("operation", ""),
        "source_kb": state.get("source_kb", ""),
        "target_kb": state.get("target_kb", ""),
        "source_id": state.get("source_id", ""),
    }
    for key in ("mode", "wiki_chunk_ids", "wiki_summary"):
        value = state.get(key)
        if value:
            updated_state[key] = value
    updated_state["phase"] = TRANSFER_PHASE_DONE
    updated_metadata = dict(metadata)
    updated_metadata[TRANSFER_METADATA_KEY] = updated_state
    if isinstance(raw_metadata, bytes):
        knowledge["metadata"] = json.dumps(
            updated_metadata, separators=(",", ":")
        ).encode("utf-8")
    elif isinstance(raw_metadata, str):
        knowledge["metadata"] = json.dumps(updated_metadata, separators=(",", ":"))
    else:
        knowledge["metadata"] = updated_metadata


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


def _document_metadata_mapping(value: Any) -> Mapping[str, Any] | None:
    """Decode metadata like Go's ``json.Unmarshal`` into a map value."""
    if isinstance(value, (str, bytes)):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        if decoded is None:
            return {}
        return decoded if isinstance(decoded, Mapping) else None
    return _mapping(value)


def _validate_transfer_state_fields(state: Mapping[str, Any]) -> None:
    string_fields = (
        "task_id",
        "operation",
        "source_kb",
        "target_kb",
        "source_id",
        "mode",
        "wiki_summary",
        "phase",
    )
    if any(not isinstance(state.get(key, ""), str) for key in string_fields):
        raise SkipRetryError("invalid knowledge transfer metadata")
    chunk_ids = state.get("wiki_chunk_ids", [])
    if chunk_ids is not None and (
        not isinstance(chunk_ids, list)
        or any(
            not isinstance(chunk_id, str) for chunk_id in chunk_ids
        )
    ):
        raise SkipRetryError("invalid knowledge transfer metadata")


__all__ = [
    "TRANSFER_METADATA_KEY",
    "TRANSFER_OPERATION_MOVE",
    "TRANSFER_PHASE_DONE",
    "TRANSFER_PHASE_MOVING",
    "TRANSFER_PHASE_REPARSE_PENDING",
    "validate_document_processing_transfer_state",
    "validate_processing_knowledge",
]
