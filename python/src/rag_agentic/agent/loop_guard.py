"""Per-turn response progress guards for the agent loop.

Ports the repeated-response and consecutive output-truncation counters from
``internal/agent/engine.go``. The engine owns event emission and state
finalization; this object only tracks response sequences and reports when a
guard trips.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_agentic.agent.response_policy import is_length_finish_reason
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import ChatResponse

MAX_REPEATED_RESPONSE_ROUNDS = 2
MAX_CONSECUTIVE_LENGTH_ROUNDS = 3
TRUNCATED_ANSWER_FALLBACK = (
    "Sorry, this answer kept hitting the model's per-response output limit "
    "before any text was produced. Try narrowing the question, or raise the agent's "
    "max_completion_tokens setting."
)
STALLED_ANSWER_FALLBACK = "I'm sorry, I was unable to generate a response. Please try again."


@dataclass(frozen=True)
class LoopGuardDecision:
    """Result of observing one response against the per-turn guards."""

    stop: bool = False
    reason: str = ""
    answer: str = ""
    truncated: bool = False


class ResponseLoopGuard:
    """Detect consecutive length cutoffs and identical plain responses."""

    def __init__(
        self,
        *,
        max_repeated_rounds: int = MAX_REPEATED_RESPONSE_ROUNDS,
        max_length_rounds: int = MAX_CONSECUTIVE_LENGTH_ROUNDS,
    ) -> None:
        if max_repeated_rounds < 1 or max_length_rounds < 1:
            raise ValueError("loop guard limits must be positive")
        self.max_repeated_rounds = max_repeated_rounds
        self.max_length_rounds = max_length_rounds
        self._consecutive_length = 0
        self._consecutive_same_content = 0
        self._saw_plain_round = False
        self.reset()

    def reset(self) -> None:
        """Clear all response streaks at the start of a new agent turn."""
        self._consecutive_length = 0
        self._consecutive_same_content = 0
        self._saw_plain_round = False
        self._last_response_content = ""

    def observe(self, response: ChatResponse) -> LoopGuardDecision:
        """Observe a round; return a terminal decision only when a limit trips.

        Length-limit rounds are counted independently of tool-call presence,
        since repeated truncation inside tool arguments is the failure mode
        this guard prevents. Identical-content rounds only count when there
        are no tool calls; tool work resets that sequence.
        """
        if is_length_finish_reason(response.finish_reason):
            self._consecutive_length += 1
            if self._consecutive_length >= self.max_length_rounds:
                answer = (
                    response.content
                    if _trim_go_space(response.content) and not response.tool_calls
                    else TRUNCATED_ANSWER_FALLBACK
                )
                return LoopGuardDecision(
                    stop=True,
                    reason="consecutive_length",
                    answer=answer,
                    truncated=True,
                )
        else:
            self._consecutive_length = 0

        if response.tool_calls:
            self._consecutive_same_content = 0
            self._saw_plain_round = False
            self._last_response_content = ""
            return LoopGuardDecision()

        if self._saw_plain_round and response.content == self._last_response_content:
            self._consecutive_same_content += 1
        else:
            self._consecutive_same_content = 0
        self._saw_plain_round = True
        self._last_response_content = response.content

        if self._consecutive_same_content >= self.max_repeated_rounds:
            return LoopGuardDecision(
                stop=True,
                reason="repeated_response",
                answer=(
                    response.content
                    if _trim_go_space(response.content)
                    else STALLED_ANSWER_FALLBACK
                ),
            )
        return LoopGuardDecision()
