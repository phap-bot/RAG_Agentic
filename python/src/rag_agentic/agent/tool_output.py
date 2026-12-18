"""Bound model-visible tool output while preserving useful context edges."""

from __future__ import annotations


DEFAULT_MAX_TOOL_OUTPUT = 24_000
TRUNCATION_MARKER_RESERVE = 200
_HEAD_RATIO = 0.7


def truncate_tool_output(output: str, max_chars: int) -> str:
    """Keep the head and tail of oversized output, counted in Unicode code points."""
    rune_count = len(output)
    if max_chars <= 0 or rune_count <= max_chars:
        return output

    usable = max_chars - TRUNCATION_MARKER_RESERVE
    if usable <= 0:
        return output[:max_chars]
    head_size = int(usable * _HEAD_RATIO)
    tail_size = max(usable - head_size, 0)
    marker = (
        f"\n\n... [output truncated: {rune_count} → {max_chars} chars, "
        f"showing first {head_size} + last {tail_size}] ...\n\n"
    )
    if tail_size == 0:
        return output[:head_size] + marker
    return output[:head_size] + marker + output[-tail_size:]
