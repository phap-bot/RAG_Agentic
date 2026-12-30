"""Durable StreamManager-backed implementation of the agent SteerSink port."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import logging
from threading import Event, RLock
from typing import Any, Protocol

from rag_agentic.agent.steer import SteerSink
from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.stream_manager import StreamEvent, StreamManager


logger = logging.getLogger(__name__)
MAX_STEER_DRAIN_BATCH = 20
MAX_STEER_PERSIST_ATTEMPTS = 3
STEER_DELIVERY_INJECT = "inject"
STEER_DELIVERY_AFTER = "after"


class SteerMessageRepository(Protocol):
    def create_message(self, message: ConversationMessage) -> ConversationMessage: ...

    def delete_message(self, session_id: str, message_id: str) -> bool: ...


class AgentStreamSteerSink(SteerSink):
    """Poll inject-ready events and durably persist each accepted user row."""

    def __init__(
        self,
        streams: StreamManager,
        request_id: str,
        messages: SteerMessageRepository | None,
    ) -> None:
        self._streams = streams
        self._request_id = request_id
        self._messages = messages
        self._lock = RLock()
        self._injected_ids: set[str] = set()
        self._persist_failures: dict[str, int] = {}
        self._drained_offset = 0
        self._last_user_message_id = ""

    def poll_steer(
        self,
        session_id: str,
        message_id: str,
        last_offset: int,
        *,
        cancellation_event: Event | None = None,
    ) -> tuple[Sequence[Mapping[str, Any]], int]:
        if cancellation_event is not None and cancellation_event.is_set():
            return (), last_offset
        events, total = self._streams.get_steer_events(session_id, message_id, 0)
        pending: list[Mapping[str, Any]] = []
        for event in events:
            delivery = (
                STEER_DELIVERY_AFTER
                if event.data.get("delivery") == STEER_DELIVERY_AFTER
                else STEER_DELIVERY_INJECT
            )
            if delivery == STEER_DELIVERY_AFTER:
                continue
            if self._has_injected(event.id) or event.data.get("consumed") is True:
                continue
            if len(pending) >= MAX_STEER_DRAIN_BATCH:
                break
            raw: dict[str, Any] = {"id": event.id, "content": event.content}
            mentioned_items = event.data.get("mentioned_items")
            if isinstance(mentioned_items, Sequence) and not isinstance(
                mentioned_items, (str, bytes, bytearray)
            ):
                raw["mentioned_items"] = mentioned_items
            channel = event.data.get("channel")
            if isinstance(channel, str):
                raw["channel"] = channel
            if isinstance(event.data.get("delivery"), str):
                raw["delivery"] = event.data["delivery"]
            pending.append(raw)
        with self._lock:
            self._drained_offset = max(self._drained_offset, total)
        return pending, total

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
    ) -> str:
        if self._messages is None:
            return ""
        if cancellation_event is not None and cancellation_event.is_set():
            return ""
        existing = self._persisted_user_message_id(session_id, message_id, steer_id)
        if existing:
            self._mark_injected(steer_id)
            with self._lock:
                self._last_user_message_id = existing
            return existing

        normalized_channel = channel.strip() or "web"
        message = ConversationMessage(
            id="",
            session_id=session_id,
            role="user",
            content=content,
            request_id=self._request_id,
            mentioned_items=_mentioned_item_records(mentioned_items),
            channel=normalized_channel,
            is_completed=True,
            created_at=datetime.now(timezone.utc),
        )
        try:
            created = self._messages.create_message(message)
        except Exception:
            logger.exception(
                "steer user message persistence failed session_id=%s steer_id=%s",
                session_id,
                steer_id,
            )
            self._record_persist_failure(session_id, message_id, steer_id)
            return ""

        updated = False
        try:
            updated = self._streams.update_steer_event_data(
                session_id,
                message_id,
                steer_id,
                {"consumed": True, "user_message_id": created.id},
            )
        except Exception:
            logger.warning(
                "steer consume flag update failed session_id=%s steer_id=%s",
                session_id,
                steer_id,
                exc_info=True,
            )
        if not updated:
            try:
                self._messages.delete_message(session_id, created.id)
            except Exception:
                logger.warning(
                    "steer persistence rollback failed session_id=%s message_id=%s",
                    session_id,
                    created.id,
                    exc_info=True,
                )
            existing = self._persisted_user_message_id(session_id, message_id, steer_id)
            if existing:
                self._mark_injected(steer_id)
                with self._lock:
                    self._last_user_message_id = existing
                return existing
            return ""

        self._mark_injected(steer_id)
        with self._lock:
            self._last_user_message_id = created.id
        return created.id

    @property
    def drained_offset(self) -> int:
        with self._lock:
            return self._drained_offset

    @property
    def last_user_message_id(self) -> str:
        with self._lock:
            return self._last_user_message_id

    def injected_ids(self) -> set[str]:
        with self._lock:
            return set(self._injected_ids)

    def _has_injected(self, steer_id: str) -> bool:
        if not steer_id:
            return False
        with self._lock:
            return steer_id in self._injected_ids

    def _mark_injected(self, steer_id: str) -> None:
        if not steer_id:
            return
        with self._lock:
            self._injected_ids.add(steer_id)

    def _persisted_user_message_id(
        self, session_id: str, message_id: str, steer_id: str
    ) -> str:
        if not steer_id:
            return ""
        try:
            events, _ = self._streams.get_steer_events(session_id, message_id, 0)
        except Exception:
            logger.warning(
                "steer idempotency lookup failed session_id=%s steer_id=%s",
                session_id,
                steer_id,
                exc_info=True,
            )
            return ""
        for event in events:
            if event.id == steer_id:
                value = event.data.get("user_message_id")
                return value if isinstance(value, str) else ""
        return ""

    def _record_persist_failure(
        self, session_id: str, message_id: str, steer_id: str
    ) -> None:
        if not steer_id:
            return
        with self._lock:
            attempts = self._persist_failures.get(steer_id, 0) + 1
            self._persist_failures[steer_id] = attempts
        if attempts < MAX_STEER_PERSIST_ATTEMPTS:
            return
        try:
            self._streams.update_steer_event_data(
                session_id,
                message_id,
                steer_id,
                {"consumed": True, "dropped": True},
            )
        except Exception:
            logger.warning(
                "steer dropped flag update failed session_id=%s steer_id=%s",
                session_id,
                steer_id,
                exc_info=True,
            )
        self._mark_injected(steer_id)
        logger.error(
            "steer message dropped after %d persistence failures session_id=%s message_id=%s steer_id=%s",
            attempts,
            session_id,
            message_id,
            steer_id,
        )


def pending_steer_backlog(
    streams: StreamManager,
    session_id: str,
    message_id: str,
    injected_ids: Sequence[str] | set[str] = (),
) -> tuple[StreamEvent, ...]:
    """Return unconsumed messages that need a follow-up turn after shutdown."""
    events, _total = streams.get_steer_events(session_id, message_id, 0)
    already_injected = set(injected_ids)
    return tuple(
        event
        for event in events
        if event.data.get("consumed") is not True and event.id not in already_injected
    )


def copy_steer_events(events: Sequence[StreamEvent]) -> tuple[StreamEvent, ...]:
    """Copy pending events before rebinding them to a follow-up stream key."""
    return tuple(
        StreamEvent(
            id=event.id,
            type=event.type,
            content=event.content,
            done=event.done,
            timestamp=event.timestamp,
            data=deepcopy(event.data),
            usage=event.usage,
        )
        for event in events
    )


def _mentioned_item_records(value: Any) -> tuple[Mapping[str, object], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return ()
    fields = (
        "id",
        "name",
        "type",
        "kb_type",
        "kb_id",
        "kb_name",
        "service_id",
        "skill_name",
    )
    records = []
    for item in value:
        if isinstance(item, Mapping):
            records.append({field: item.get(field, "") for field in fields})
    return tuple(records)


__all__ = [
    "AgentStreamSteerSink",
    "MAX_STEER_DRAIN_BATCH",
    "MAX_STEER_PERSIST_ATTEMPTS",
    "copy_steer_events",
    "pending_steer_backlog",
]
