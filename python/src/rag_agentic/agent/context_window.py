"""Coordinate context compaction, overflow recovery, and tool-result trimming."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event

from rag_agentic.agent.compaction import CompactionSettings
from rag_agentic.agent.compactor import CompactionCancelled, CompactionReason, CompactionResult
from rag_agentic.agent.compaction_overflow import response_hit_context_limit
from rag_agentic.agent.token import Estimator
from rag_agentic.agent.tool_result_budget import (
    tool_result_budget,
    trim_tool_results_to_budget,
)
from rag_agentic.models.api import ChatResponse, Message, TokenUsage


MIN_FREED_FRACTION = 20
CONTEXT_SAFETY_TOKENS = 4096
DEFAULT_COMPLETION_BUDGET = 4096


class ContextWindowBudgetError(RuntimeError):
    """The final prompt cannot leave a usable completion budget in the window."""


class ContextWindowController:
    """Keep ReAct context under budget and prevent repeated no-op rewrites."""

    def __init__(
        self,
        compactor,
        estimator: Estimator,
        *,
        settings: CompactionSettings | None = None,
        completion_budget: int = 0,
        checkpoint_sink: Callable[[object], None] | None = None,
    ) -> None:
        self.compactor = compactor
        self.estimator = estimator
        self.settings = settings or getattr(compactor, "settings", CompactionSettings())
        self.completion_budget = completion_budget
        self.checkpoint_sink = checkpoint_sink
        self.last_usage = None
        self.last_sent_count = 0
        self.overflow_recovered = False
        self.compaction_exhausted_at = 0
        self.context_rewrites = 0

    def reset_turn(self) -> None:
        """Clear request-local accounting before a new agent execution."""
        self.last_usage = None
        self.last_sent_count = 0
        self.overflow_recovered = False
        self.compaction_exhausted_at = 0
        self.context_rewrites = 0

    def manage_context_window(
        self,
        messages: list[Message],
        current_tokens: int,
        *,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> tuple[list[Message], bool]:
        if not self.settings.should_compact(current_tokens):
            return messages, False
        compacted, changed = self.run_compaction(
            messages,
            CompactionReason.THRESHOLD,
            cancellation_event=cancellation_event,
            on_compaction=on_compaction,
        )
        if changed:
            current_tokens = self.estimator.estimate_messages(compacted)
            if not self.settings.should_compact(current_tokens):
                return compacted, True
        trimmed, did_trim = self.trim_tool_results(compacted)
        return trimmed, changed or did_trim

    def run_compaction(
        self,
        messages: list[Message],
        reason: CompactionReason | str,
        *,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> tuple[list[Message], bool]:
        if self.compactor is None:
            return messages, False
        if self.compaction_exhausted_at > 0 and len(messages) <= self.compaction_exhausted_at:
            return messages, False
        try:
            result = self.compactor.compact(
                messages, reason, cancellation_event=cancellation_event
            )
        except CompactionCancelled:
            raise
        except Exception:
            self.compaction_exhausted_at = len(messages)
            return messages, False

        if result.freed < result.tokens_before // MIN_FREED_FRACTION:
            self.compaction_exhausted_at = len(messages)
            self._save_checkpoint(result.checkpoint)
            return messages, False

        self._save_checkpoint(result.checkpoint)
        if on_compaction is not None:
            on_compaction(result)
        self.context_rewrites += 1
        self.last_usage = None
        self.last_sent_count = 0
        self.compaction_exhausted_at = 0
        return result.messages, True

    def force_compaction(
        self,
        messages: list[Message],
        *,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> list[Message]:
        compacted, changed = self.run_compaction(
            messages,
            CompactionReason.OVERFLOW,
            cancellation_event=cancellation_event,
            on_compaction=on_compaction,
        )
        if changed:
            return compacted
        trimmed, _ = self.trim_tool_results(messages)
        return trimmed

    def trim_tool_results(self, messages: list[Message]) -> tuple[list[Message], bool]:
        trimmed, changed = trim_tool_results_to_budget(
            messages,
            self.estimator,
            tool_result_budget(self.settings.max_context_tokens),
        )
        if changed:
            self.context_rewrites += 1
        return trimmed, changed

    def prepare_final_answer(
        self,
        messages: list[Message],
        notice: str,
        *,
        completion_budget: int,
        input_overhead_tokens: int = 0,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> tuple[list[Message], int]:
        """Compact final-synthesis history and fit its output budget to the window."""
        max_context = self.settings.max_context_tokens
        if max_context <= 0:
            return messages, completion_budget

        input_budget = max(
            max_context - completion_budget - CONTEXT_SAFETY_TOKENS - input_overhead_tokens,
            1,
        )
        if self.final_answer_input_tokens(messages, notice) > input_budget:
            compacted, changed = self.run_compaction(
                messages,
                CompactionReason.THRESHOLD,
                cancellation_event=cancellation_event,
                on_compaction=on_compaction,
            )
            messages = compacted
            input_tokens = self.final_answer_input_tokens(messages, notice)
            if input_tokens > input_budget:
                messages, _ = self._trim_final_tool_results(messages, notice, input_budget)

        available = (
            max_context
            - self.final_answer_input_tokens(messages, notice)
            - input_overhead_tokens
            - CONTEXT_SAFETY_TOKENS
        )
        clamped_budget = max(min(completion_budget, available), 1)
        if (
            self.final_answer_input_tokens(messages, notice)
            + input_overhead_tokens
            + clamped_budget
            > max_context
        ):
            raise ContextWindowBudgetError(
                "final answer synthesis cannot fit after compaction: estimated input "
                f"{self.final_answer_input_tokens(messages, notice) + input_overhead_tokens} "
                "tokens plus completion "
                f"budget {clamped_budget} exceeds context window {max_context}"
            )
        return messages, clamped_budget

    def recover_final_answer_overflow(
        self,
        messages: list[Message],
        notice: str,
        *,
        completion_budget: int | None = None,
        input_overhead_tokens: int = 0,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> tuple[list[Message], bool]:
        """Give final synthesis its own overflow repair, independent of ReAct."""
        if self.settings.max_context_tokens <= 0:
            return messages, False
        before = self.final_answer_input_tokens(messages, notice)
        compacted, changed = self.run_compaction(
            messages,
            CompactionReason.OVERFLOW,
            cancellation_event=cancellation_event,
            on_compaction=on_compaction,
        )
        input_budget = max(
            self.settings.max_context_tokens
            - (completion_budget or self.completion_budget or DEFAULT_COMPLETION_BUDGET)
            - CONTEXT_SAFETY_TOKENS
            - input_overhead_tokens,
            1,
        )
        if self.final_answer_input_tokens(compacted, notice) > input_budget or not changed:
            compacted, _ = self._trim_final_tool_results(compacted, notice, input_budget)
        return compacted, self.final_answer_input_tokens(compacted, notice) < before

    def final_answer_input_tokens(self, messages: list[Message], notice: str) -> int:
        return self.estimator.estimate_messages(messages) + self.estimator.estimate_message(
            Message(role="system", content=notice)
        )

    def _trim_final_tool_results(
        self,
        messages: list[Message],
        notice: str,
        input_budget: int,
    ) -> tuple[list[Message], bool]:
        input_tokens = self.final_answer_input_tokens(messages, notice)
        tool_tokens = sum(
            self.estimator.estimate_message(message)
            for message in messages
            if message.role == "tool"
        )
        budget = min(
            tool_result_budget(self.settings.max_context_tokens),
            max(input_budget - (input_tokens - tool_tokens), 1),
        )
        trimmed, changed = trim_tool_results_to_budget(messages, self.estimator, budget)
        if changed:
            self.context_rewrites += 1
        return trimmed, changed

    def recover_overflow(
        self,
        messages: list[Message],
        *,
        cancellation_event: Event | None = None,
        on_compaction: Callable[[CompactionResult], None] | None = None,
    ) -> tuple[list[Message], bool]:
        """Allow exactly one forced compact-and-retry path per agent turn."""
        if self.overflow_recovered:
            return messages, False
        self.overflow_recovered = True
        recovered = self.force_compaction(
            messages,
            cancellation_event=cancellation_event,
            on_compaction=on_compaction,
        )
        return recovered, recovered is not messages

    def estimate_current_tokens(self, messages: list[Message]) -> int:
        """Use provider usage as baseline and estimate only the newer suffix."""
        baseline = _context_tokens_from_usage(self.last_usage)
        if baseline > 0 and 0 < self.last_sent_count <= len(messages):
            start = self.last_sent_count
            # The previous response starts at this position and is already in
            # completion_tokens; avoid counting that assistant turn twice.
            if start < len(messages) and messages[start].role == "assistant":
                start += 1
            return baseline + self.estimator.estimate_messages(messages[start:])
        return self.estimator.estimate_messages(messages)

    def record_usage(self, usage: TokenUsage, sent_message_count: int) -> None:
        """Remember the latest provider baseline and message boundary."""
        if usage.total_tokens > 0:
            self.last_usage = usage
        self.last_sent_count = sent_message_count

    def response_hit_context_limit(self, response: ChatResponse | None) -> bool:
        return response_hit_context_limit(
            response,
            self.settings.max_context_tokens,
            self.completion_budget,
        )

    def _save_checkpoint(self, checkpoint) -> None:
        if checkpoint is not None and self.checkpoint_sink is not None:
            self.checkpoint_sink(checkpoint)


def _context_tokens_from_usage(usage: TokenUsage | None) -> int:
    if usage is None:
        return 0
    if usage.total_tokens > 0:
        return usage.total_tokens
    return usage.prompt_tokens + usage.completion_tokens
