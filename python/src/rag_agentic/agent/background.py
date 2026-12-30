"""Background activity leases, completion notices, and agent-run delivery.

Ported from ``internal/background``, ``internal/agent/background.go`` and
``types.BackgroundInjection`` (see the repository LICENSE). The host owns
delivery and acknowledgement state. The agent carries notice text and IDs
through the transcript so they can be acknowledged after persistence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from threading import Event
from threading import Lock
from typing import Protocol


NOTICE_RETENTION = timedelta(hours=24)
ERR_ACTIVITY_LIMIT = RuntimeError("background: activity limit reached")


@dataclass(frozen=True)
class SessionRef:
    tenant_id: int
    session_id: str


@dataclass(frozen=True)
class BackgroundActivity:
    id: str
    kind: str
    title: str = ""
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class BackgroundNotice:
    id: str
    kind: str
    text: str
    finished_at: datetime


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class ActivityRegistry(Protocol):
    def add(
        self, session: SessionRef, activity: BackgroundActivity, lease: timedelta, kind_cap: int
    ) -> None: ...

    def renew(self, session: SessionRef, activity_id: str, lease: timedelta) -> bool: ...

    def remove(self, session: SessionRef, activity_id: str) -> None: ...

    def list(self, session: SessionRef) -> list[BackgroundActivity]: ...


class NoticeInbox(Protocol):
    def push(self, session: SessionRef, notice: BackgroundNotice) -> bool: ...

    def pending(self, session: SessionRef) -> list[BackgroundNotice]: ...

    def ack(self, session: SessionRef, notice_ids: Sequence[str]) -> None: ...

    def clear(self, session: SessionRef) -> None: ...


@dataclass(frozen=True)
class _LeasedActivity:
    item: BackgroundActivity
    deadline: datetime


class MemoryActivityRegistry:
    """Single-process activity registry with expiring, renewable leases."""

    def __init__(self, clock: Clock | None = None):
        self._clock = clock or SystemClock()
        self._lock = Lock()
        self._items: dict[SessionRef, dict[str, _LeasedActivity]] = {}

    def _live_locked(self, session: SessionRef, now: datetime) -> dict[str, _LeasedActivity]:
        items = self._items.get(session, {})
        for activity_id, leased in tuple(items.items()):
            if now >= leased.deadline:
                del items[activity_id]
        if not items:
            self._items.pop(session, None)
        return items

    def add(
        self, session: SessionRef, activity: BackgroundActivity, lease: timedelta, kind_cap: int
    ) -> None:
        with self._lock:
            now = self._clock.now()
            items = self._live_locked(session, now)
            if activity.id in items:
                items[activity.id] = _LeasedActivity(items[activity.id].item, now + lease)
                return
            if kind_cap > 0 and sum(item.item.kind == activity.kind for item in items.values()) >= kind_cap:
                raise ERR_ACTIVITY_LIMIT
            items[activity.id] = _LeasedActivity(activity, now + lease)
            self._items[session] = items

    def renew(self, session: SessionRef, activity_id: str, lease: timedelta) -> bool:
        with self._lock:
            now = self._clock.now()
            items = self._live_locked(session, now)
            current = items.get(activity_id)
            if current is None:
                return False
            items[activity_id] = _LeasedActivity(current.item, now + lease)
            return True

    def remove(self, session: SessionRef, activity_id: str) -> None:
        with self._lock:
            items = self._items.get(session)
            if items is not None:
                items.pop(activity_id, None)
                if not items:
                    self._items.pop(session, None)

    def list(self, session: SessionRef) -> list[BackgroundActivity]:
        with self._lock:
            items = self._live_locked(session, self._clock.now())
            return [leased.item for leased in items.values()]


class MemoryNoticeInbox:
    """Deduplicated completion notices retained until acknowledgement."""

    def __init__(self, clock: Clock | None = None):
        self._clock = clock or SystemClock()
        self._lock = Lock()
        self._notices: dict[SessionRef, dict[str, BackgroundNotice]] = {}

    def push(self, session: SessionRef, notice: BackgroundNotice) -> bool:
        with self._lock:
            notices = self._notices.setdefault(session, {})
            if notice.id in notices:
                return False
            notices[notice.id] = notice
            return True

    def pending(self, session: SessionRef) -> list[BackgroundNotice]:
        with self._lock:
            notices = self._notices.get(session, {})
            cutoff = self._clock.now() - NOTICE_RETENTION
            for notice_id, notice in tuple(notices.items()):
                if notice.finished_at < cutoff:
                    del notices[notice_id]
            if not notices:
                self._notices.pop(session, None)
            return sorted(notices.values(), key=lambda notice: (notice.finished_at, notice.id))

    def ack(self, session: SessionRef, notice_ids: Sequence[str]) -> None:
        with self._lock:
            notices = self._notices.get(session)
            if notices is None:
                return
            for notice_id in notice_ids:
                notices.pop(notice_id, None)
            if not notices:
                self._notices.pop(session, None)

    def clear(self, session: SessionRef) -> None:
        with self._lock:
            self._notices.pop(session, None)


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


class RunNotices:
    """Choose unseen completion notices and scoped running-work reminders."""

    def __init__(self, session: SessionRef, registry: ActivityRegistry, inbox: NoticeInbox):
        self._session = session
        self._registry = registry
        self._inbox = inbox
        self._lock = Lock()
        self._listed = False
        self._seen: set[str] = set()
        self._started: set[str] = set()
        self._reminded: set[str] = set()
        self._new_seen: list[str] = []

    def mark_started(self, activity_id: str) -> None:
        if activity_id:
            with self._lock:
                self._started.add(activity_id)

    def mark_seen(self, *activity_ids: str) -> None:
        with self._lock:
            for activity_id in activity_ids:
                if activity_id and activity_id not in self._seen:
                    self._seen.add(activity_id)
                    self._new_seen.append(activity_id)

    def take_seen(self) -> list[str]:
        with self._lock:
            result, self._new_seen = self._new_seen, []
            return result

    def round_start(self, *, cancellation_event: Event | None = None) -> BackgroundDelivery:
        with self._lock:
            first = not self._listed
        lines = []
        if first:
            live = self._registry.list(self._session)
            if live:
                lines.append(
                    "Background work still running in this session: "
                    + self._describe(live)
                    + "."
                )
        notices = self._inbox.pending(self._session)
        with self._lock:
            self._listed = True
            return self._deliver_locked(notices, lines)

    def before_final(self, *, cancellation_event: Event | None = None) -> BackgroundDelivery:
        notices = self._inbox.pending(self._session)
        live = self._registry.list(self._session)
        with self._lock:
            remind = [item for item in live if item.id in self._started and item.id not in self._reminded]
            lines = []
            if remind:
                self._reminded.update(item.id for item in remind)
                lines.append(
                    "Background work you started in this turn is still running: "
                    + self._describe(remind)
                    + ". Finish your answer. Its result will arrive when it completes. "
                    "Call work_wait only if you cannot answer without that output."
                )
            return self._deliver_locked(notices, lines)

    def _deliver_locked(
        self, notices: Sequence[BackgroundNotice], lines: Sequence[str]
    ) -> BackgroundDelivery:
        text = []
        ack_ids = []
        for notice in notices:
            if notice.id in self._seen or not notice.text.strip():
                continue
            self._seen.add(notice.id)
            text.append(notice.text)
            ack_ids.append(notice.id)
        text.extend(lines)
        return BackgroundDelivery(text="\n".join(text), ack_ids=ack_ids)

    @staticmethod
    def _describe(items: Sequence[BackgroundActivity]) -> str:
        ordered = sorted(items, key=lambda item: (item.started_at, item.id))
        return ", ".join(f"{item.title} ({item.id})" if item.title else item.id for item in ordered)
