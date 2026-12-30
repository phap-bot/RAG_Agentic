from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.agent.background import (
    ERR_ACTIVITY_LIMIT,
    NOTICE_RETENTION,
    BackgroundActivity,
    BackgroundNotice,
    MemoryActivityRegistry,
    MemoryNoticeInbox,
    RunNotices,
    SessionRef,
)


class FakeClock:
    def __init__(self):
        self.current = datetime(2026, 10, 14, 10, 0, tzinfo=timezone.utc)

    def now(self):
        return self.current

    def advance(self, delta):
        self.current += delta


def test_activity_registry_enforces_per_kind_cap_and_renews_leases():
    clock = FakeClock()
    registry = MemoryActivityRegistry(clock)
    session = SessionRef(1, "session")
    first = BackgroundActivity("sj_1", "shell", "build", clock.now())

    registry.add(session, first, timedelta(seconds=10), 1)
    with pytest.raises(RuntimeError, match="activity limit") as error:
        registry.add(session, BackgroundActivity("sj_2", "shell"), timedelta(seconds=10), 1)
    assert error.value is ERR_ACTIVITY_LIMIT
    registry.add(session, BackgroundActivity("sj_1", "other"), timedelta(seconds=20), 1)

    clock.advance(timedelta(seconds=11))
    assert registry.renew(session, "sj_1", timedelta(seconds=5))
    clock.advance(timedelta(seconds=5))
    assert registry.list(session) == []
    assert not registry.renew(session, "sj_1", timedelta(seconds=5))


def test_notice_inbox_deduplicates_sorts_expires_and_acknowledges():
    clock = FakeClock()
    inbox = MemoryNoticeInbox(clock)
    session = SessionRef(1, "session")
    older = BackgroundNotice("sj_a", "shell", "build", clock.now() - timedelta(minutes=1))
    newer = BackgroundNotice("sj_b", "shell", "test", clock.now())

    assert inbox.push(session, newer)
    assert not inbox.push(session, BackgroundNotice("sj_b", "other", "ignored", clock.now()))
    assert inbox.push(session, older)
    assert inbox.pending(session) == [older, newer]
    inbox.ack(session, ["sj_a", "missing"])
    assert inbox.pending(session) == [newer]
    clock.advance(NOTICE_RETENTION + timedelta(seconds=1))
    assert inbox.pending(session) == []


def test_run_notices_lists_live_work_once_delivers_notices_once_and_reminds_started_work():
    clock = FakeClock()
    registry = MemoryActivityRegistry(clock)
    inbox = MemoryNoticeInbox(clock)
    session = SessionRef(7, "session")
    registry.add(
        session,
        BackgroundActivity("sj_b", "shell", "tests", clock.now() + timedelta(seconds=1)),
        timedelta(hours=1),
        0,
    )
    registry.add(
        session,
        BackgroundActivity("sj_a", "shell", "build", clock.now()),
        timedelta(hours=1),
        0,
    )
    inbox.push(session, BackgroundNotice("sj_done", "shell", "lint passed", clock.now()))
    run = RunNotices(session, registry, inbox)
    run.mark_started("sj_b")

    first = run.round_start()
    assert first.text == (
        "lint passed\nBackground work still running in this session: build (sj_a), tests (sj_b)."
    )
    assert first.ack_ids == ["sj_done"]
    assert run.round_start().text == ""

    reminder = run.before_final()
    assert reminder.text == (
        "Background work you started in this turn is still running: tests (sj_b). "
        "Finish your answer. Its result will arrive when it completes. "
        "Call work_wait only if you cannot answer without that output."
    )
    assert run.before_final().text == ""


def test_run_notices_mark_seen_returns_each_id_once():
    run = RunNotices(SessionRef(1, "s"), MemoryActivityRegistry(), MemoryNoticeInbox())
    run.mark_seen("sj_1", "sj_1", "")
    assert run.take_seen() == ["sj_1"]
    assert run.take_seen() == []


def test_activity_cap_error_is_the_shared_sentinel():
    assert str(ERR_ACTIVITY_LIMIT) == "background: activity limit reached"
