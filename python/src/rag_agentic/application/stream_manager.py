"""In-process storage contract for append-only agent stream events."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
import ssl
from threading import RLock
from typing import Any, Protocol
from urllib.parse import urlsplit

from rag_agentic.models.api import TokenUsage


@dataclass(slots=True)
class StreamEvent:
    id: str = ""
    type: str = ""
    content: str = ""
    done: bool = False
    timestamp: datetime | None = None
    data: dict[str, Any] = field(default_factory=dict)
    usage: TokenUsage | None = None


class StreamManager(Protocol):
    def append_event(
        self, session_id: str, message_id: str, event: StreamEvent
    ) -> None: ...

    def get_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]: ...

    def reset_events(self, session_id: str, message_id: str) -> None: ...

    def append_steer_events(
        self, session_id: str, message_id: str, events: Sequence[StreamEvent]
    ) -> None: ...

    def get_steer_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]: ...

    def update_steer_event_data(
        self, session_id: str, message_id: str, event_id: str, data: Mapping[str, Any]
    ) -> bool: ...

    def delete_steer_event(
        self, session_id: str, message_id: str, event_id: str
    ) -> bool: ...

    def set_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None: ...

    def claim_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None: ...

    def get_live_run(self, session_id: str) -> tuple[str, str]: ...

    def clear_live_run(self, session_id: str, assistant_message_id: str) -> None: ...

    def drop_message_streams(
        self, session_id: str, message_ids: Sequence[str]
    ) -> None: ...


class LiveRunExistsError(RuntimeError):
    """Raised when a session already has a different live assistant turn."""


@dataclass(slots=True)
class _StreamData:
    events: list[StreamEvent] = field(default_factory=list)
    steer_events: list[StreamEvent] = field(default_factory=list)
    lock: RLock = field(default_factory=RLock)


@dataclass(frozen=True, slots=True)
class _LiveRun:
    assistant_message_id: str
    request_id: str


class MemoryStreamManager:
    """Thread-safe, single-process implementation of the Go stream contract."""

    def __init__(self) -> None:
        self._streams: dict[str, dict[str, _StreamData]] = {}
        self._live_runs: dict[str, _LiveRun] = {}
        self._lock = RLock()

    def _get_stream(
        self, session_id: str, message_id: str, *, create: bool = False
    ) -> _StreamData | None:
        with self._lock:
            session = self._streams.get(session_id)
            if session is None:
                if not create:
                    return None
                session = self._streams.setdefault(session_id, {})
            stream = session.get(message_id)
            if stream is None and create:
                stream = _StreamData()
                session[message_id] = stream
            return stream

    @staticmethod
    def _stamp(event: StreamEvent) -> None:
        if event.timestamp is None:
            event.timestamp = datetime.now(timezone.utc)

    def append_event(
        self, session_id: str, message_id: str, event: StreamEvent
    ) -> None:
        stream = self._get_stream(session_id, message_id, create=True)
        assert stream is not None
        with stream.lock:
            self._stamp(event)
            stream.events.append(event)

    def get_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]:
        offset = max(from_offset, 0)
        stream = self._get_stream(session_id, message_id)
        if stream is None:
            return [], offset
        with stream.lock:
            if offset >= len(stream.events):
                return [], offset
            return list(stream.events[offset:]), len(stream.events)

    def reset_events(self, session_id: str, message_id: str) -> None:
        stream = self._get_stream(session_id, message_id)
        if stream is None:
            return
        with stream.lock:
            stream.events.clear()

    def append_steer_events(
        self, session_id: str, message_id: str, events: Sequence[StreamEvent]
    ) -> None:
        if not events:
            return
        stream = self._get_stream(session_id, message_id, create=True)
        assert stream is not None
        with stream.lock:
            seen = {event.id for event in stream.steer_events if event.id}
            for event in events:
                if event.id and event.id in seen:
                    continue
                seen.add(event.id)
                self._stamp(event)
                stream.steer_events.append(event)

    def get_steer_events(
        self, session_id: str, message_id: str, from_offset: int
    ) -> tuple[list[StreamEvent], int]:
        offset = max(from_offset, 0)
        stream = self._get_stream(session_id, message_id)
        if stream is None:
            return [], offset
        with stream.lock:
            if offset >= len(stream.steer_events):
                return [], offset
            return list(stream.steer_events[offset:]), len(stream.steer_events)

    def update_steer_event_data(
        self, session_id: str, message_id: str, event_id: str, data: Mapping[str, Any]
    ) -> bool:
        stream = self._get_stream(session_id, message_id)
        if stream is None:
            return False
        with stream.lock:
            for event in stream.steer_events:
                if event.id == event_id:
                    event.data = {**event.data, **data}
                    return True
        return False

    def delete_steer_event(
        self, session_id: str, message_id: str, event_id: str
    ) -> bool:
        stream = self._get_stream(session_id, message_id)
        if stream is None:
            return False
        with stream.lock:
            for index, event in enumerate(stream.steer_events):
                if event.id != event_id:
                    continue
                if event.data.get("consumed") is True:
                    return False
                del stream.steer_events[index]
                return True
        return False

    def set_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None:
        with self._lock:
            current = self._live_runs.get(session_id)
            if (
                current is not None
                and current.assistant_message_id != assistant_message_id
            ):
                raise LiveRunExistsError("session already has a live run")
            self._live_runs[session_id] = _LiveRun(assistant_message_id, request_id)

    def claim_live_run(
        self, session_id: str, assistant_message_id: str, request_id: str
    ) -> None:
        with self._lock:
            self._live_runs[session_id] = _LiveRun(assistant_message_id, request_id)

    def get_live_run(self, session_id: str) -> tuple[str, str]:
        with self._lock:
            current = self._live_runs.get(session_id)
            return (
                (current.assistant_message_id, current.request_id)
                if current
                else ("", "")
            )

    def clear_live_run(self, session_id: str, assistant_message_id: str) -> None:
        with self._lock:
            current = self._live_runs.get(session_id)
            if (
                current is not None
                and current.assistant_message_id == assistant_message_id
            ):
                del self._live_runs[session_id]

    def drop_message_streams(self, session_id: str, message_ids: Sequence[str]) -> None:
        if not session_id or not message_ids:
            return
        with self._lock:
            session = self._streams.get(session_id)
            if session is not None:
                for message_id in message_ids:
                    session.pop(message_id, None)
                if not session:
                    del self._streams[session_id]
            current = self._live_runs.get(session_id)
            if current is not None and current.assistant_message_id in message_ids:
                del self._live_runs[session_id]


def create_stream_manager(
    *, redis_client: Any = None, environ: Mapping[str, str] | None = None
) -> StreamManager:
    """Select memory or Redis storage with the Go factory's environment rules."""
    settings = os.environ if environ is None else environ
    mode = settings.get("STREAM_MANAGER_TYPE", "").strip().lower()
    redis_address = settings.get("REDIS_ADDR", "").strip()
    if mode == "memory":
        return MemoryStreamManager()
    if mode not in {"", "redis"}:
        return MemoryStreamManager()
    if mode == "" and redis_client is None and not redis_address:
        return MemoryStreamManager()
    if redis_client is None and not redis_address:
        raise ValueError("REDIS_ADDR is required when STREAM_MANAGER_TYPE=redis")

    from rag_agentic.application.redis_stream_manager import (
        DEFAULT_STREAM_TTL_SECONDS,
        RedisStreamManager,
    )
    from redis import Redis

    owns_client = redis_client is None
    client = redis_client
    if client is None:
        url = redis_address if "://" in redis_address else f"redis://{redis_address}"
        try:
            options: dict[str, Any] = {
                "username": settings.get("REDIS_USERNAME") or None,
                "password": settings.get("REDIS_PASSWORD") or None,
                "db": _redis_database(settings.get("REDIS_DB", "0")),
            }
            tls_enabled = (
                settings.get("REDIS_USE_TLS", "").strip().lower() == "true"
                or urlsplit(url).scheme == "rediss"
            )
            if tls_enabled:
                insecure = (
                    settings.get("REDIS_TLS_INSECURE_SKIP_VERIFY", "").strip().lower()
                    == "true"
                )
                options.update(
                    ssl=True,
                    ssl_min_version=ssl.TLSVersion.TLSv1_2,
                    ssl_cert_reqs=ssl.CERT_NONE if insecure else ssl.CERT_REQUIRED,
                    ssl_check_hostname=not insecure,
                )
            client = Redis.from_url(url, **options)
            client.ping()
        except Exception as exc:
            if client is not None:
                client.close()
            raise RuntimeError("failed to connect to Redis for stream storage") from exc
    manager = RedisStreamManager(
        client,
        prefix=settings.get("REDIS_PREFIX", ""),
        ttl_seconds=DEFAULT_STREAM_TTL_SECONDS,
        owns_client=owns_client,
    )
    return manager


def _redis_database(value: str) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


__all__ = [
    "LiveRunExistsError",
    "MemoryStreamManager",
    "StreamEvent",
    "StreamManager",
    "create_stream_manager",
]
