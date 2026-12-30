from dataclasses import replace
from threading import Event

from rag_agentic.application.agent_steer_sink import (
    AgentStreamSteerSink,
    copy_steer_events,
    pending_steer_backlog,
)
from rag_agentic.application.stream_manager import MemoryStreamManager, StreamEvent


class Messages:
    def __init__(self, *, fail_count=0):
        self.rows = {}
        self.fail_count = fail_count
        self.created = []
        self.deleted = []

    def create_message(self, message):
        if self.fail_count:
            self.fail_count -= 1
            raise RuntimeError("database unavailable")
        created = replace(message, id=f"user-{len(self.created) + 1}")
        self.created.append(created)
        self.rows[created.id] = created
        return created

    def delete_message(self, session_id, message_id):
        self.deleted.append((session_id, message_id))
        return self.rows.pop(message_id, None) is not None


def _event(steer_id, content, delivery="inject", **data):
    return StreamEvent(
        id=steer_id,
        type="steer",
        content=content,
        done=True,
        data={"delivery": delivery, "channel": "web", **data},
    )


def test_sink_poll_skips_after_and_consumed_events_and_picks_up_promoted_event():
    streams = MemoryStreamManager()
    streams.append_steer_events(
        "session-1",
        "assistant-1",
        [
            _event("inject-1", "now"),
            _event("after-1", "later", delivery="after"),
            _event("consumed-1", "already", consumed=True),
        ],
    )
    sink = AgentStreamSteerSink(streams, "request-1", Messages())

    events, offset = sink.poll_steer("session-1", "assistant-1", 0)

    assert [event["id"] for event in events] == ["inject-1"]
    assert offset == 3
    assert sink.drained_offset == 3
    streams.update_steer_event_data(
        "session-1", "assistant-1", "after-1", {"delivery": "inject"}
    )
    promoted, _ = sink.poll_steer("session-1", "assistant-1", offset)
    assert [event["id"] for event in promoted] == ["inject-1", "after-1"]


def test_sink_persists_user_row_then_marks_event_consumed_and_is_idempotent():
    streams = MemoryStreamManager()
    streams.append_steer_events(
        "session-1",
        "assistant-1",
        [
            _event(
                "steer-1",
                "review this",
                mentioned_items=[{"id": "kb-1", "type": "kb"}],
                channel="",
            )
        ],
    )
    messages = Messages()
    sink = AgentStreamSteerSink(streams, "request-1", messages)

    first = sink.persist_steer_message(
        "session-1",
        "assistant-1",
        "steer-1",
        "review this",
        [{"id": "kb-1", "type": "kb"}],
        " ",
    )
    second = sink.persist_steer_message(
        "session-1", "assistant-1", "steer-1", "review this", None, "api"
    )

    assert first == second == "user-1"
    assert len(messages.created) == 1
    row = messages.created[0]
    assert (row.role, row.content, row.request_id, row.channel, row.is_completed) == (
        "user",
        "review this",
        "request-1",
        "web",
        True,
    )
    assert row.mentioned_items == (
        {
            "id": "kb-1",
            "name": "",
            "type": "kb",
            "kb_type": "",
            "kb_id": "",
            "kb_name": "",
            "service_id": "",
            "skill_name": "",
        },
    )
    events, _ = streams.get_steer_events("session-1", "assistant-1", 0)
    assert events[0].data["consumed"] is True
    assert events[0].data["user_message_id"] == "user-1"
    assert sink.injected_ids() == {"steer-1"}
    assert sink.last_user_message_id == "user-1"


def test_sink_rolls_back_user_row_when_consume_update_fails():
    class FailingUpdateStreams(MemoryStreamManager):
        def update_steer_event_data(self, *args, **kwargs):
            return False

    streams = FailingUpdateStreams()
    streams.append_steer_events("session-1", "assistant-1", [_event("steer-1", "text")])
    messages = Messages()
    sink = AgentStreamSteerSink(streams, "request-1", messages)

    assert not sink.persist_steer_message(
        "session-1", "assistant-1", "steer-1", "text", None, "web"
    )
    assert messages.rows == {}
    assert messages.deleted == [("session-1", "user-1")]
    assert not sink.injected_ids()


def test_sink_drops_unpersistable_head_after_three_failures_and_unblocks_next():
    streams = MemoryStreamManager()
    streams.append_steer_events(
        "session-1",
        "assistant-1",
        [_event("bad", "unwritable"), _event("next", "continue")],
    )
    sink = AgentStreamSteerSink(streams, "request-1", Messages(fail_count=3))
    for _ in range(2):
        assert not sink.persist_steer_message(
            "session-1", "assistant-1", "bad", "unwritable", None, "web"
        )
        pending, _ = sink.poll_steer("session-1", "assistant-1", 0)
        assert [event["id"] for event in pending] == ["bad", "next"]

    assert not sink.persist_steer_message(
        "session-1", "assistant-1", "bad", "unwritable", None, "web"
    )
    pending, _ = sink.poll_steer("session-1", "assistant-1", 0)
    assert [event["id"] for event in pending] == ["next"]
    stored, _ = streams.get_steer_events("session-1", "assistant-1", 0)
    assert stored[0].data["consumed"] is True
    assert stored[0].data["dropped"] is True
    assert sink.injected_ids() == {"bad"}


def test_sink_honors_cancellation_without_polling_or_persisting():
    streams = MemoryStreamManager()
    streams.append_steer_events("session-1", "assistant-1", [_event("steer-1", "text")])
    messages = Messages()
    sink = AgentStreamSteerSink(streams, "request-1", messages)
    canceled = Event()
    canceled.set()

    assert sink.poll_steer(
        "session-1", "assistant-1", 7, cancellation_event=canceled
    ) == ((), 7)
    assert not sink.persist_steer_message(
        "session-1",
        "assistant-1",
        "steer-1",
        "text",
        None,
        "web",
        cancellation_event=canceled,
    )
    assert not messages.created


def test_pending_backlog_skips_consumed_and_injected_events_and_copies_payloads():
    streams = MemoryStreamManager()
    streams.append_steer_events(
        "session-1",
        "assistant-old",
        [
            _event("already-injected", "in flight"),
            _event("consumed", "persisted", consumed=True),
            _event("after-1", "next turn", delivery="after", custom={"x": 1}),
            _event("after-2", "after that", delivery="after"),
        ],
    )

    backlog = pending_steer_backlog(
        streams, "session-1", "assistant-old", {"already-injected"}
    )
    copied = copy_steer_events(backlog)

    assert [event.id for event in backlog] == ["after-1", "after-2"]
    assert [event.id for event in copied] == ["after-1", "after-2"]
    assert copied[0] is not backlog[0]
    assert copied[0].data is not backlog[0].data
    copied[0].data["custom"]["x"] = 2
    stored, _ = streams.get_steer_events("session-1", "assistant-old", 0)
    assert stored[2].data["custom"] == {"x": 1}
