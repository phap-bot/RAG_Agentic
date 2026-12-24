"""Bounded recovery policy for model rounds with no usable answer."""

from __future__ import annotations

from dataclasses import dataclass


MAX_EMPTY_RESPONSE_RETRIES = 2
STALLED_ANSWER_FALLBACK = "I'm sorry, I was unable to generate a response. Please try again."
EMPTY_RESPONSE_RETRY_NOTICE = (
    '<runtime_event>\n'
    '{"source":"runtime","type":"empty_response_retry","message":"The'
    " previous model response contained no usable answer or tool calls. Continue the "
    "existing task from the current state. Tools and waiting remain available; "
    'provide a final response when the task is ready to conclude."}\n'
    "</runtime_event>"
)


@dataclass(frozen=True)
class EmptyResponseDecision:
    """Whether to retry an empty round or finish with a user-facing fallback."""

    retry: bool
    attempt: int
    runtime_notice: str = ""
    fallback_answer: str = ""


class EmptyResponseRetryPolicy:
    """Allow two runtime-directed retries, then provide a bounded fallback."""

    def __init__(
        self,
        *,
        max_retries: int = MAX_EMPTY_RESPONSE_RETRIES,
        fallback_answer: str = STALLED_ANSWER_FALLBACK,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if not fallback_answer:
            raise ValueError("fallback_answer cannot be empty")
        self.max_retries = max_retries
        self.fallback_answer = fallback_answer
        self.attempts = 0
        self.reset()

    def reset(self) -> None:
        """Clear retry state at the start of a new agent turn."""
        self.attempts = 0
        self._pending_notice = ""

    def record_empty_response(self) -> EmptyResponseDecision:
        """Schedule a retry notice until the retry limit, then return fallback."""
        self.attempts += 1
        if self.attempts <= self.max_retries:
            self._pending_notice = EMPTY_RESPONSE_RETRY_NOTICE
            return EmptyResponseDecision(
                retry=True,
                attempt=self.attempts,
                runtime_notice=self._pending_notice,
            )
        self._pending_notice = ""
        return EmptyResponseDecision(
            retry=False,
            attempt=self.attempts,
            fallback_answer=self.fallback_answer,
        )

    def take_runtime_notice(self) -> str:
        """Return and clear a pending notice for the next model request."""
        notice = self._pending_notice
        self._pending_notice = ""
        return notice
