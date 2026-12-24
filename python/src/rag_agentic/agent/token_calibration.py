"""Learn provider token scaling from consecutive agent prompts."""

from __future__ import annotations

from dataclasses import dataclass

from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message, Tool


MIN_PLAUSIBLE_TOKEN_RATIO = 0.3
MAX_PLAUSIBLE_TOKEN_RATIO = 3.0
MIN_CALIBRATION_TOKENS = 256


@dataclass
class TokenCalibration:
    """Accumulate comparable prompt deltas and adjust a calibrated estimator."""

    estimator: Estimator

    def __post_init__(self) -> None:
        self.raw_estimator = self.estimator.unscaled()
        self.reset()

    def reset(self) -> None:
        """Clear per-turn samples while retaining the calibrated scale."""
        self.provider_tokens = 0.0
        self.estimated_tokens = 0.0
        self.previous_prompt_tokens = 0
        self.previous_sent_count = 0
        self.previous_tool_tokens = 0
        self.previous_context_rewrites = 0

    def observe(
        self,
        *,
        messages: list[Message],
        sent_count: int,
        tools: list[Tool],
        prompt_tokens: int,
        context_rewrites: int,
    ) -> float:
        """Record provider prompt usage and return the current calibrated scale."""
        if prompt_tokens <= 0:
            return self.estimator.scale

        tool_tokens = self.raw_estimator.estimate_tools(tools)
        comparable = (
            self.previous_prompt_tokens > 0
            and prompt_tokens > self.previous_prompt_tokens
            and self.previous_context_rewrites == context_rewrites
            and self.previous_tool_tokens == tool_tokens
            and self.previous_sent_count > 0
            and self.previous_sent_count < sent_count <= len(messages)
        )
        if comparable:
            appended = messages[self.previous_sent_count : sent_count]
            estimated = sum(self.raw_estimator.estimate_message(message) for message in appended)
            counted = prompt_tokens - self.previous_prompt_tokens
            ratio = counted / estimated if estimated else 0.0
            if (
                estimated > 0
                and not has_image_parts(appended)
                and MIN_PLAUSIBLE_TOKEN_RATIO <= ratio <= MAX_PLAUSIBLE_TOKEN_RATIO
            ):
                self.provider_tokens += counted
                self.estimated_tokens += estimated

        self.previous_prompt_tokens = prompt_tokens
        self.previous_sent_count = sent_count
        self.previous_tool_tokens = tool_tokens
        self.previous_context_rewrites = context_rewrites

        if self.estimated_tokens >= MIN_CALIBRATION_TOKENS:
            self.estimator.set_scale(self.provider_tokens / self.estimated_tokens)
        return self.estimator.scale


def has_image_parts(messages: list[Message]) -> bool:
    for message in messages:
        if message.images:
            return True
        if any(part.image_url is not None or part.type == "image_url" for part in message.multi_content):
            return True
    return False
