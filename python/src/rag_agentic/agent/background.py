"""Run-scoped background-work delivery contract for the agent loop.

Ported from ``internal/agent/background.go`` and
``types.BackgroundInjection`` (see the repository LICENSE). The host owns
delivery and acknowledgement state; the agent carries notice text and IDs
through the transcript so they can be acknowledged after persistence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from threading import Event
from typing import Protocol


@dataclass(frozen=True)
class BackgroundDelivery:
    """Notice text and IDs to acknowledge after its assistant step is persisted."""

    text: str = ""
    ack_ids: list[str] = field(default_factory=list)


class BackgroundRun(Protocol):
    """Read notices at round start/final boundaries and collect seen work IDs."""

    def round_start(
        self, *, cancellation_event: Event | None = None
    ) -> BackgroundDelivery: ...

    def before_final(
        self, *, cancellation_event: Event | None = None
    ) -> BackgroundDelivery: ...

    def take_seen(self) -> Sequence[str]: ...


def background_notices_content(text: str) -> str:
    """Keep runtime notices distinct from user supplied instructions."""
    return "<background_notices>\n" + text.strip() + "\n</background_notices>"
