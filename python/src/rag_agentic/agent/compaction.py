"""Context cut selection for agent conversation compaction."""

from __future__ import annotations

from dataclasses import dataclass

from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message


@dataclass(frozen=True)
class CutPoint:
    """Boundary between summarized history and the verbatim recent suffix."""

    first_kept_idx: int
    turn_start_idx: int
    is_split_turn: bool = False


def history_start(messages: list[Message]) -> int:
    """Return the first index eligible for compaction, preserving system prompt."""
    return 1 if messages and messages[0].role == "system" else 0


def find_cut_point(
    messages: list[Message],
    start: int,
    keep_recent_tokens: int,
    estimator: Estimator,
) -> CutPoint:
    """Keep the largest suffix within budget without orphaning tool results.

    The token budget alone determines the cut. If a turn itself is larger than
    the budget, it may be split at an assistant message and marked accordingly.
    """
    if start < 0:
        start = 0

    cut_idx = len(messages) - 1
    while cut_idx >= start and messages[cut_idx].role == "tool":
        cut_idx -= 1
    if cut_idx < start:
        return CutPoint(first_kept_idx=start, turn_start_idx=-1)

    accumulated = 0
    for index in range(len(messages) - 1, start - 1, -1):
        accumulated += estimator.estimate_message(messages[index])
        if accumulated > keep_recent_tokens:
            break
        if messages[index].role != "tool":
            cut_idx = index

    if messages[cut_idx].role == "user":
        return CutPoint(first_kept_idx=cut_idx, turn_start_idx=-1)

    turn_start = _find_turn_start(messages, cut_idx, start)
    return CutPoint(
        first_kept_idx=cut_idx,
        turn_start_idx=turn_start,
        is_split_turn=turn_start >= 0,
    )


def _find_turn_start(messages: list[Message], entry_idx: int, start: int) -> int:
    for index in range(entry_idx, start - 1, -1):
        if messages[index].role == "user":
            return index
    return -1
