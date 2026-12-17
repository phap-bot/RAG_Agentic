"""Post-process state decisions and pending-slot reconciliation.

This ports the deterministic state gates in Go
``KnowledgePostProcessService.Handle``. Database compare-and-swap operations,
wiki-op transactions, and task execution remain the responsibility of the
repository/handler boundary.
"""

from __future__ import annotations

from enum import Enum


class PostProcessAction(str, Enum):
    """The single state-dependent action a post-process delivery may take."""

    SKIP_ABORTED = "skip_aborted"
    RETRY_WIKI_TRIGGER = "retry_wiki_trigger"
    SKIP_NON_PROCESSING = "skip_non_processing"
    COMPLETE_WITHOUT_SUBTASKS = "complete_without_subtasks"
    ENTER_FINALIZING = "enter_finalizing"


PARSE_STATUS_PROCESSING = "processing"
PARSE_STATUS_FINALIZING = "finalizing"
PARSE_STATUS_CANCELLED = "cancelled"
PARSE_STATUS_DELETING = "deleting"


def decide_post_process_action(
    parse_status: str,
    *,
    expected_subtasks: int,
    wiki_enabled: bool,
) -> PostProcessAction:
    """Select the Go handler's state gate without performing repository I/O.

    The order is significant: aborted records never enqueue work, while a
    finalizing wiki record retries its durable trigger before the generic
    non-processing guard. A zero-task processing record uses its own atomic
    completion operation instead of briefly entering ``finalizing``.
    """
    if expected_subtasks < 0:
        raise ValueError("expected subtask count cannot be negative")
    if parse_status in {PARSE_STATUS_CANCELLED, PARSE_STATUS_DELETING}:
        return PostProcessAction.SKIP_ABORTED
    if parse_status == PARSE_STATUS_FINALIZING and wiki_enabled:
        return PostProcessAction.RETRY_WIKI_TRIGGER
    if parse_status != PARSE_STATUS_PROCESSING:
        return PostProcessAction.SKIP_NON_PROCESSING
    if expected_subtasks == 0:
        return PostProcessAction.COMPLETE_WITHOUT_SUBTASKS
    return PostProcessAction.ENTER_FINALIZING


def count_unowned_subtask_slots(
    *,
    question_batches: int,
    graph_chunks: int,
    summary_planned: bool,
    wiki_planned: bool,
    summary_enqueued: bool,
    question_batches_enqueued: int,
    graph_chunks_enqueued: int,
    wiki_slot_owned: bool,
) -> int:
    """Return the seeded slots whose tasks have no worker to drain them.

    Auto-tag tasks are intentionally absent: they do not own a pending slot.
    ``wiki_planned`` counts only when the atomic state/pending-op handoff gave
    this delivery ownership of the durable wiki operation.
    """
    planned = question_batches + graph_chunks + int(summary_planned) + int(wiki_planned)
    enqueued = (
        question_batches_enqueued
        + graph_chunks_enqueued
        + int(summary_enqueued)
        + int(wiki_slot_owned)
    )
    if min(
        question_batches,
        graph_chunks,
        question_batches_enqueued,
        graph_chunks_enqueued,
    ) < 0:
        raise ValueError("subtask counts cannot be negative")
    if question_batches_enqueued > question_batches:
        raise ValueError("enqueued question batches exceed seeded slots")
    if graph_chunks_enqueued > graph_chunks:
        raise ValueError("enqueued graph tasks exceed seeded slots")
    if summary_enqueued and not summary_planned:
        raise ValueError("summary task enqueued without a seeded slot")
    if wiki_slot_owned and not wiki_planned:
        raise ValueError("wiki slot owned without a seeded slot")
    return planned - enqueued


__all__ = [
    "PARSE_STATUS_CANCELLED",
    "PARSE_STATUS_DELETING",
    "PARSE_STATUS_FINALIZING",
    "PARSE_STATUS_PROCESSING",
    "PostProcessAction",
    "count_unowned_subtask_slots",
    "decide_post_process_action",
]
