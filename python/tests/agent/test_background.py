from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.agent.background import (
    ERR_ACTIVITY_LIMIT,
    NOTICE_RETENTION,
    BackgroundActivity,
    BackgroundNotice,
    Lifecycle,
    Listeners,
    MemoryActivityRegistry,
    MemoryNoticeInbox,
    RunNotices,
    SessionRef,
    acknowledge_persisted_notices,
    background_notice_ids,
)
from rag_agentic.models.agent import AgentStep, BackgroundInjection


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


def test_persisted_notice_ids_are_deduplicated_in_step_order_and_acknowledged():
    steps = [
        AgentStep(background_injections=[BackgroundInjection("notice", ["sj_1", "sj_2"])]),
        AgentStep(background_seen_ids=["sj_2", "sj_3", ""]),
    ]
    assert background_notice_ids(steps) == ["sj_1", "sj_2", "sj_3"]

    session = SessionRef(1, "session")
    inbox = MemoryNoticeInbox()
    for notice_id in ("sj_1", "sj_2", "sj_3", "sj_4"):
        inbox.push(
            session,
            BackgroundNotice(notice_id, "shell", notice_id, datetime.now(timezone.utc)),
        )
    acknowledge_persisted_notices(inbox, session, steps)

    assert [notice.id for notice in inbox.pending(session)] == ["sj_4"]


def test_lifecycle_registers_before_start_and_removes_on_start_failure():
    session = SessionRef(1, "session")
    registry = MemoryActivityRegistry()
    inbox = MemoryNoticeInbox()
    lifecycle = Lifecycle(registry, inbox)
    activity = BackgroundActivity("sj_1", "shell")

    def fail_start():
        assert registry.list(session) == [activity]
        raise ValueError("start failed")

    with pytest.raises(ValueError, match="start failed"):
        lifecycle.begin(session, activity, timedelta(minutes=1), 0, fail_start)
    assert registry.list(session) == []


def test_lifecycle_pushes_notice_before_removing_and_emits_once():
    session = SessionRef(1, "session")
    registry = MemoryActivityRegistry()
    inbox = MemoryNoticeInbox()
    activity = BackgroundActivity("sj_1", "shell")
    registry.add(session, activity, timedelta(minutes=1), 0)
    emitted = []

    class Events:
        def emit_work_finished(self, event_session, parent_message_id, result):
            assert inbox.pending(event_session)[0].id == "sj_1"
            assert registry.list(event_session) == [activity]
            emitted.append((parent_message_id, result))

    lifecycle = Lifecycle(registry, inbox, events=Events())
    notice = BackgroundNotice("sj_1", "shell", "build finished", datetime.now(timezone.utc))
    lifecycle.finish(session, notice, {"state": "succeeded"}, "msg")
    lifecycle.finish(session, notice, {"state": "succeeded"}, "msg")

    assert emitted == [("msg", {"state": "succeeded"})]
    assert registry.list(session) == []
    assert inbox.pending(session) == [notice]


def test_lifecycle_listeners_preserve_order_and_clear_shared_state_only_after_success():
    session = SessionRef(1, "session")
    registry = MemoryActivityRegistry()
    inbox = MemoryNoticeInbox()
    activity = BackgroundActivity("sj_1", "shell")
    notice = BackgroundNotice("sj_1", "shell", "finished", datetime.now(timezone.utc))
    registry.add(session, activity, timedelta(minutes=1), 0)
    inbox.push(session, notice)
    calls = []

    class Listener:
        def __init__(self, name, failure=None):
            self.name = name
            self.failure = failure

        def on_stop(self, _session):
            calls.append((self.name, "stop"))

        def on_delete(self, _session):
            calls.append((self.name, "delete"))
            if self.failure:
                raise self.failure

    listeners = Listeners(registry, inbox)
    listeners.register(Listener("first", ValueError("cannot stop job")))
    listeners.register(Listener("second"))
    listeners.notify_stop(session)
    with pytest.raises(RuntimeError, match="cannot stop job"):
        listeners.notify_delete(session)
    assert calls == [("first", "stop"), ("second", "stop"), ("first", "delete"), ("second", "delete")]
    assert registry.list(session) == [activity]
    assert inbox.pending(session) == [notice]

    successful = Listeners(registry, inbox)
    successful.register(Listener("cleanup"))
    successful.notify_delete(session)
    assert registry.list(session) == []
    assert inbox.pending(session) == []
