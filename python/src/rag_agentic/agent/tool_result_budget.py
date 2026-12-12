"""Lossily trim tool outputs only when context-window recovery needs it."""

from __future__ import annotations

from dataclasses import replace

from rag_agentic.agent.token import Estimator
from rag_agentic.models.api import Message


MIN_TOOL_RESULT_TOKENS = 8 * 1024
MAX_TOOL_RESULT_TOKENS = 32 * 1024
TOOL_RESULT_TOKEN_FRACTION = 5
_MCP_CATALOG_TOOL = "discover_mcp_tools"


def tool_result_budget(max_context_tokens: int) -> int:
    if max_context_tokens <= 0:
        return MAX_TOOL_RESULT_TOKENS
    return min(
        max(max_context_tokens // TOOL_RESULT_TOKEN_FRACTION, MIN_TOOL_RESULT_TOKENS),
        MAX_TOOL_RESULT_TOKENS,
    )


def trim_tool_results_to_budget(
    messages: list[Message], estimator: Estimator | None, budget: int
) -> tuple[list[Message], bool]:
    """Fit all tool outputs to budget, preserving assistant calls and newest data."""
    if estimator is None or budget <= 0 or not messages:
        return messages, False

    tool_indexes = [index for index, message in enumerate(messages) if message.role == "tool"]
    total = sum(estimator.estimate_message(messages[index]) for index in tool_indexes)
    if total <= budget or not tool_indexes:
        return messages, False

    output = list(messages)
    base_costs: dict[int, int] = {}
    remaining = budget
    for index in tool_indexes:
        marker_message = replace(
            messages[index],
            content=compacted_tool_result_marker(messages[index].content),
        )
        output[index] = marker_message
        cost = estimator.estimate_message(marker_message)
        base_costs[index] = cost
        remaining -= cost
    remaining = max(remaining, 0)

    for index in reversed(tool_indexes):
        full_cost = estimator.estimate_message(messages[index])
        extra = full_cost - base_costs[index]
        if extra <= remaining:
            output[index] = messages[index]
            remaining -= extra
        else:
            output[index] = compact_tool_message(
                messages[index], base_costs[index] + remaining, estimator
            )
            remaining = 0
    return output, True


def compacted_tool_result_marker(content: str) -> str:
    original_bytes = len(content.encode("utf-8"))
    return (
        f"[Tool result compacted: original_bytes={original_bytes}. "
        "Re-run the tool with narrower filters or a smaller range if more detail is needed.]"
    )


def compact_tool_message(
    message: Message, max_tokens: int, estimator: Estimator
) -> Message:
    marker_message = replace(
        message, content=compacted_tool_result_marker(message.content)
    )
    if message.name == _MCP_CATALOG_TOOL:
        marker_message.content = (
            "[MCP directory result omitted to fit the context budget. Use smaller list pages. "
            "If a single describe result cannot fit, report that limitation; do not invoke a tool "
            "using a partial schema.]"
        )
        return marker_message

    runes = message.content
    if not runes or estimator.estimate_message(marker_message) >= max_tokens:
        return marker_message

    best = marker_message
    low, high = 1, len(runes)
    while low <= high:
        keep = low + (high - low) // 2
        head = keep // 4
        tail = keep - head
        candidate = replace(
            marker_message,
            content=(
                f"{marker_message.content}\n\n{runes[:head]}"
                f"\n...[tool result preview omitted]...\n{runes[len(runes)-tail:]}"
            ),
        )
        if estimator.estimate_message(candidate) <= max_tokens:
            best = candidate
            low = keep + 1
        else:
            high = keep - 1
    return best
