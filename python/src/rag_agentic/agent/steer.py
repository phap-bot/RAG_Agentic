"""Contracts and prompt formatting for mid-run user steering.

Ported from ``internal/agent/steer.go`` and
``types.SteerSink`` (see the repository LICENSE). The persisted user text
remains unchanged; only model input receives the continuation envelope.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from threading import Event
from typing import Any, Protocol

STEER_CONTINUATION_GUIDANCE = (
    "This is guidance for the task in progress. Apply it and continue unfinished work "
    "unless the user explicitly changes or cancels the task."
)


class SteerSink(Protocol):
    """Poll pending steering events and persist each accepted user message."""

    def poll_steer(
        self,
        session_id: str,
        message_id: str,
        last_offset: int,
        *,
        cancellation_event: Event | None = None,
    ) -> tuple[Sequence[Mapping[str, Any]], int]: ...

    def persist_steer_message(
        self,
        session_id: str,
        message_id: str,
        steer_id: str,
        content: str,
        mentioned_items: Any,
        channel: str,
        *,
        cancellation_event: Event | None = None,
    ) -> str: ...


def sanitize_steer_content(content: str) -> str:
    """Normalize line endings and whitespace like the chat query pipeline."""
    return content.replace("\r\n", "\n").replace("\r", "\n").strip()


def has_pending_input(
    sink: SteerSink,
    session_id: str,
    message_id: str,
    *,
    cancellation_event: Event | None = None,
) -> bool:
    """Peek for nonblank steer text without consuming or persisting it."""
    try:
        events, _ = sink.poll_steer(
            session_id,
            message_id,
            0,
            cancellation_event=cancellation_event,
        )
    except Exception:
        return False
    return any(
        isinstance(event.get("content"), str)
        and bool(sanitize_steer_content(event["content"]))
        for event in events
    )


def steer_message_content(content: str) -> str:
    """Wrap steering text so the model treats it as an update to live work."""
    return (
        f"<steer_message>\n{content}\n</steer_message>\n"
        f"<continue_task>\n{STEER_CONTINUATION_GUIDANCE}\n</continue_task>"
    )
