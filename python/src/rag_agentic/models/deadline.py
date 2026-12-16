"""Deadline-aware cancellation events for outbound model operations."""

from __future__ import annotations

from threading import Event
from time import monotonic


class DeadlineEvent(Event):
    """Combine caller cancellation with a total operation deadline.

    The object is an ``Event`` so transports can interrupt socket operations
    when either the caller cancels or the operation's overall deadline expires.
    """

    def __init__(self, parent: Event | None, timeout: float):
        super().__init__()
        self._parent = parent
        self._deadline = monotonic() + max(0.0, timeout)

    def is_set(self) -> bool:
        return (
            super().is_set()
            or (self._parent is not None and self._parent.is_set())
            or monotonic() >= self._deadline
        )

    def wait(self, timeout: float | None = None) -> bool:
        wake_at = monotonic() + timeout if timeout is not None else None
        while not self.is_set():
            remaining = self._deadline - monotonic()
            if wake_at is not None:
                remaining = min(remaining, wake_at - monotonic())
            if remaining <= 0:
                return self.is_set()
            remaining = min(remaining, 0.05)
            if self._parent is not None:
                self._parent.wait(remaining)
            else:
                super().wait(remaining)
        return True
