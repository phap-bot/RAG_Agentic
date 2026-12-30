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
from typing import Any, Callable, Protocol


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


class SessionLifecycleListener(Protocol):
    def on_stop(self, session: SessionRef) -> None: ...

    def on_delete(self, session: SessionRef) -> None: ...


class SessionKeepAliver(Protocol):
    def keep_alive(self, session: SessionRef) -> None: ...


class WorkEventEmitter(Protocol):
    def emit_work_finished(self, session: SessionRef, parent_message_id: str, result: Any) -> None: ...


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


class Lifecycle:
    """Keep shared state ordered around background work transitions."""

    def __init__(
        self,
        registry: ActivityRegistry,
        inbox: NoticeInbox,
        *,
        keep_alive: SessionKeepAliver | None = None,
        events: WorkEventEmitter | None = None,
        log: Callable[[str], None] | None = None,
    ):
        self.registry = registry
        self.inbox = inbox
        self.keep_alive_service = keep_alive
        self.events = events
        self.log = log or (lambda _message: None)

    def _keep_alive(self, session: SessionRef) -> None:
        if self.keep_alive_service is None:
            return
        try:
            self.keep_alive_service.keep_alive(session)
        except Exception as exc:
            self.log(f"[Background] keep-alive failed session={session.session_id}: {exc}")

    def begin(
        self,
        session: SessionRef,
        activity: BackgroundActivity,
        lease: timedelta,
        kind_cap: int,
        start: Callable[[], None],
    ) -> None:
        self.registry.add(session, activity, lease, kind_cap)
        try:
            start()
        except Exception:
            try:
                self.registry.remove(session, activity.id)
            except Exception as cleanup_error:
                self.log(
                    f"[Background] remove after failed start session={session.session_id} "
                    f"id={activity.id}: {cleanup_error}"
                )
            raise
        self._keep_alive(session)

    def alive(self, session: SessionRef, activity_id: str, lease: timedelta) -> bool:
        found = self.registry.renew(session, activity_id, lease)
        if found:
            self._keep_alive(session)
        return found

    def finish(
        self,
        session: SessionRef,
        notice: BackgroundNotice,
        result: Any,
        parent_message_id: str,
    ) -> None:
        first = self.inbox.push(session, notice)
        if first and self.events is not None:
            try:
                self.events.emit_work_finished(session, parent_message_id, result)
            except Exception as exc:
                self.log(
                    f"[Background] emit work_finished failed session={session.session_id} "
                    f"id={notice.id}: {exc}"
                )
        self.registry.remove(session, notice.id)

    def discard(self, session: SessionRef, activity_id: str) -> None:
        self.registry.remove(session, activity_id)


class Listeners:
    """Invoke lifecycle listeners in registration order and clean shared state."""

    def __init__(
        self,
        registry: ActivityRegistry | None = None,
        inbox: NoticeInbox | None = None,
        *,
        log: Callable[[str], None] | None = None,
    ):
        self.registry = registry
        self.inbox = inbox
        self.log = log or (lambda _message: None)
        self._lock = Lock()
        self._listeners: list[SessionLifecycleListener] = []

    def register(self, listener: SessionLifecycleListener) -> None:
        with self._lock:
            self._listeners.append(listener)

    def _snapshot(self) -> tuple[SessionLifecycleListener, ...]:
        with self._lock:
            return tuple(self._listeners)

    def notify_stop(self, session: SessionRef) -> None:
        for listener in self._snapshot():
            try:
                listener.on_stop(session)
            except Exception as exc:
                self.log(f"[Background] OnStop listener failed session={session.session_id}: {exc}")

    def notify_delete(self, session: SessionRef) -> None:
        failures = []
        for listener in self._snapshot():
            try:
                listener.on_delete(session)
            except Exception as exc:
                self.log(f"[Background] OnDelete listener failed session={session.session_id}: {exc}")
                failures.append(exc)
        if failures:
            details = "; ".join(str(error) for error in failures)
            raise RuntimeError(f"background session deletion listeners failed: {details}") from failures[0]
        if self.registry is not None:
            try:
                items = self.registry.list(session)
            except Exception as exc:
                items = []
                self.log(f"[Background] list activity on delete failed session={session.session_id}: {exc}")
            for item in items:
                try:
                    self.registry.remove(session, item.id)
                except Exception as exc:
                    self.log(
                        f"[Background] remove activity on delete failed session={session.session_id} "
                        f"id={item.id}: {exc}"
                    )
        if self.inbox is not None:
            try:
                self.inbox.clear(session)
            except Exception as exc:
                self.log(f"[Background] clear inbox on delete failed session={session.session_id}: {exc}")

    def notify_delete_aborted(self, session: SessionRef) -> None:
        for listener in self._snapshot():
            rollback = getattr(listener, "on_delete_aborted", None)
            if rollback is None:
                continue
            try:
                rollback(session)
            except Exception as exc:
                self.log(
                    f"[Background] reopen session after failed deletion "
                    f"session={session.session_id}: {exc}"
                )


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


def background_notice_ids(steps: Sequence[Any]) -> list[str]:
    """Collect notice IDs carried by persisted steps, once and in step order."""
    result = []
    seen = set()
    for step in steps:
        injections = getattr(step, "background_injections", ())
        for injection in injections:
            for notice_id in getattr(injection, "ack_ids", ()):
                if notice_id and notice_id not in seen:
                    seen.add(notice_id)
                    result.append(notice_id)
        for notice_id in getattr(step, "background_seen_ids", ()):
            if notice_id and notice_id not in seen:
                seen.add(notice_id)
                result.append(notice_id)
    return result


def acknowledge_persisted_notices(
    inbox: NoticeInbox | None,
    session: SessionRef,
    steps: Sequence[Any],
    *,
    log: Callable[[str], None] | None = None,
) -> None:
    """Ack only notices carried by a message after its persistence succeeds."""
    if inbox is None:
        return
    ids = background_notice_ids(steps)
    if not ids:
        return
    try:
        inbox.ack(session, ids)
    except Exception as exc:
        (log or (lambda _message: None))(
            f"ack background notices for persisted message failed session={session.session_id}: {exc}"
        )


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
