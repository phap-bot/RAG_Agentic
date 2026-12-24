"""Classify model responses into terminal answers and tool-work rounds.

This module ports the response decision rules from
``internal/agent/observe.go``. Event delivery stays with the Python engine so
classification can be tested independently from transport concerns.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import ChatResponse

CONTENT_FILTER_FALLBACK = (
    "Sorry, this request was blocked by the content safety policy. "
    "Please try rephrasing your question."
)


@dataclass(frozen=True)
class ResponseVerdict:
    """Engine action derived from one completed provider response."""

    done: bool
    final_answer: str = ""
    empty_content: bool = False
    truncated: bool = False


def is_natural_stop_finish_reason(reason: str) -> bool:
    """Whether the provider ended the assistant message normally."""
    return _trim_go_space(reason).lower() in {"stop", "end_turn", "stop_sequence"}


def is_length_finish_reason(reason: str) -> bool:
    """Whether the provider stopped at an output or context token limit."""
    return _trim_go_space(reason).lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
        "model_context_window_exceeded",
    }


def analyze_response(response: ChatResponse) -> ResponseVerdict:
    """Determine if a response ends the turn or leaves tool work to the engine.

    Content filter responses are terminal even when empty. Natural stops and
    output-limit responses are terminal only when there are no tool calls.
    Empty answer text remains retryable through the engine's bounded retry
    path. Tool-call rounds remain non-terminal for every finish reason.
    """
    if response.finish_reason == "content_filter" and not response.tool_calls:
        answer = response.content or CONTENT_FILTER_FALLBACK
        return ResponseVerdict(done=True, final_answer=answer)

    if is_natural_stop_finish_reason(response.finish_reason) and not response.tool_calls:
        response.content = strip_think_blocks(response.content)
        if response.content == "":
            return ResponseVerdict(done=True, empty_content=True)
        return ResponseVerdict(done=True, final_answer=response.content)

    if is_length_finish_reason(response.finish_reason) and not response.tool_calls:
        response.content = strip_think_blocks(response.content)
        if not _trim_go_space(response.content):
            return ResponseVerdict(done=True, empty_content=True)
        return ResponseVerdict(done=True, final_answer=response.content, truncated=True)

    return ResponseVerdict(done=False)
