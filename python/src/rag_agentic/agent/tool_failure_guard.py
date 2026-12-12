"""Detect repeated failures of the same model-issued tool call."""

from __future__ import annotations

from collections.abc import Mapping
import json


MAX_CONSECUTIVE_FAILED_TOOL_CALLS = 3


class FailedToolCallGuard:
    """Track one streak of identical failed tool name and argument pairs.

    A caller receives one nudge signal when the configured limit is first
    reached. Success, an unnamed call, unencodable arguments, or a different
    call clears/replaces the streak, matching ``loopGuards`` in Go.
    """

    def __init__(self, *, limit: int = MAX_CONSECUTIVE_FAILED_TOOL_CALLS) -> None:
        if limit < 1:
            raise ValueError("failed tool call limit must be positive")
        self.limit = limit
        self._signature = ""
        self._count = 0
        self._nudged = False

    def record(
        self,
        name: str,
        args: Mapping[str, object],
        *,
        success: bool = False,
    ) -> tuple[str, int, bool]:
        """Return (tool name to nudge, streak count, should nudge now)."""
        if success or not name:
            self.reset()
            return "", 0, False

        try:
            encoded_args = json.dumps(
                args,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            self.reset()
            return "", 0, False

        signature = f"{name}\0{encoded_args}"
        if signature != self._signature:
            self._signature = signature
            self._count = 1
            self._nudged = False
        else:
            self._count += 1

        if self._count >= self.limit and not self._nudged:
            self._nudged = True
            return name, self._count, True
        return "", self._count, False

    def reset(self) -> None:
        """Clear the current failure streak and its one-time nudge state."""
        self._signature = ""
        self._count = 0
        self._nudged = False
