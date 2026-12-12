"""Context cut selection for agent conversation compaction."""

from __future__ import annotations

from dataclasses import dataclass

from rag_agentic.agent.compaction_prompts import (
    INITIAL_SUMMARIZATION_INSTRUCTIONS,
    SUMMARIZATION_SYSTEM_PROMPT,
    TURN_PREFIX_INSTRUCTIONS,
    UPDATE_SUMMARIZATION_INSTRUCTIONS,
)
from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message


DEFAULT_RESERVE_TOKENS = 16_384
DEFAULT_KEEP_RECENT_TOKENS = 20_000
DEFAULT_SUMMARIZATION_STALL_TIMEOUT_SECONDS = 120.0


@dataclass(frozen=True)
class CompactionSettings:
    """Context window and token budgets that control automatic compaction."""

    enabled: bool = False
    max_context_tokens: int = 0
    reserve_tokens: int = 0
    keep_recent_tokens: int = 0
    max_summary_tokens: int = 0
    stall_timeout_seconds: float = 0.0

    def normalize(self) -> CompactionSettings:
        reserve = self.reserve_tokens if self.reserve_tokens > 0 else DEFAULT_RESERVE_TOKENS
        keep_recent = (
            self.keep_recent_tokens
            if self.keep_recent_tokens > 0
            else DEFAULT_KEEP_RECENT_TOKENS
        )
        if self.max_context_tokens > 0:
            usable = self.max_context_tokens - reserve
            quarter = usable // 4
            if quarter > 0 and keep_recent > quarter:
                keep_recent = quarter
        return CompactionSettings(
            enabled=self.enabled,
            max_context_tokens=self.max_context_tokens,
            reserve_tokens=reserve,
            keep_recent_tokens=keep_recent,
            max_summary_tokens=self.max_summary_tokens,
            stall_timeout_seconds=self.stall_timeout_seconds,
        )

    def threshold(self) -> int:
        if self.max_context_tokens <= 0:
            return 0
        return max(self.max_context_tokens - self.reserve_tokens, 1)

    def should_compact(self, context_tokens: int) -> bool:
        threshold = self.threshold()
        return self.enabled and threshold > 0 and context_tokens > threshold

    def summary_budget(self) -> int:
        budget = self.reserve_tokens * 4 // 5
        if 0 < self.max_summary_tokens < budget:
            budget = self.max_summary_tokens
        if 0 < self.keep_recent_tokens < budget:
            budget = self.keep_recent_tokens
        return max(budget, 1024)

    def turn_prefix_budget(self) -> int:
        return max(self.summary_budget() // 2, 512)

    def summarizer_input_budget(
        self, estimator: Estimator, previous_summary: str, max_tokens: int
    ) -> int:
        if self.max_context_tokens <= 0:
            return 0
        fixed = (
            max_tokens
            + summarizer_prompt_tokens(estimator)
            + estimator.estimate_string(previous_summary)
        )
        return max((self.max_context_tokens - fixed) * 9 // 10, 1)

    def summarization_stall_timeout(self) -> float:
        if self.stall_timeout_seconds > 0:
            return self.stall_timeout_seconds
        return DEFAULT_SUMMARIZATION_STALL_TIMEOUT_SECONDS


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


def summarizer_prompt_tokens(estimator: Estimator) -> int:
    """Estimate fixed prompt text plus a margin for transcript wrapper tags."""
    instructions = max(
        estimator.estimate_string(INITIAL_SUMMARIZATION_INSTRUCTIONS),
        estimator.estimate_string(UPDATE_SUMMARIZATION_INSTRUCTIONS),
        estimator.estimate_string(TURN_PREFIX_INSTRUCTIONS),
    )
    return estimator.estimate_string(SUMMARIZATION_SYSTEM_PROMPT) + instructions + 256
