from dataclasses import dataclass
from uuid import uuid4

import pytest

from rag_agentic.application.agent_steer_service import (
    AgentSteerService,
    SteerRequestError,
)
from rag_agentic.application.stream_manager import MemoryStreamManager, StreamEvent


@dataclass
class Session:
    kind: str = ""


@dataclass
class Message:
    is_completed: bool = False
    run_state: str = ""


class Sessions:
    def __init__(self, session=None, error=None):
        self.session = session or Session()
        self.error = error

    def get_owned_session(self, principal, session_id):
        if self.error:
            raise self.error
        return self.session


class Messages:
    def __init__(self, message=None, error=None):
        self.message = message or Message()
        self.error = error

    def get_message(self, session_id, message_id):
        if self.error:
            raise self.error
        return self.message


def _service(
    *,
    session=None,
    message=None,
    streams=None,
    sessions_error=None,
    messages_error=None,
):
    streams = streams or MemoryStreamManager()
    streams.set_live_run("session-1", "assistant-1", "request-1")
    service = AgentSteerService(
        streams,
        Sessions(session, sessions_error),
        Messages(message, messages_error),
    )
    return service, streams


def test_submit_steer_normalizes_query_and_persists_default_after_delivery():
    service, streams = _service()
    steer_id = str(uuid4())

    result = service.submit(
        object(),
        "session-1",
        {
            "query": "  hello\x00 world  ",
            "steer_id": steer_id,
            "mentioned_items": [{"id": "kb-1", "type": "kb", "unknown": "ignored"}],
            "channel": "web",
        },
    )

    assert result == {
        "success": True,
        "status": "queued",
        "steer_id": steer_id,
        "delivery": "after",
        "assistant_message_id": "assistant-1",
    }
    events, _ = streams.get_steer_events("session-1", "assistant-1", 0)
    assert events[0].type == "steer"
    assert events[0].content == "hello world"
    assert events[0].data["delivery"] == "after"
    assert events[0].data["mentioned_items"] == [
        {
            "id": "kb-1",
            "name": "",
            "type": "kb",
            "kb_type": "",
            "kb_id": "",
            "kb_name": "",
            "service_id": "",
            "skill_name": "",
        }
    ]


def test_submit_steer_is_idempotent_and_rejects_id_reuse_with_different_content():
    service, _streams = _service()
    steer_id = str(uuid4())
    body = {"query": "same", "steer_id": steer_id, "delivery": "inject"}
    first = service.submit(object(), "session-1", body)
    second = service.submit(object(), "session-1", body)
    assert first == second
    with pytest.raises(SteerRequestError) as raised:
        service.submit(object(), "session-1", {**body, "query": "different"})
    assert raised.value.status_code == 409


def test_submit_steer_returns_new_run_and_checks_expected_live_message():
    service, streams = _service()
    assert (
        service.submit(object(), "session-1", {"query": "hello"})["status"] == "queued"
    )
    with pytest.raises(SteerRequestError) as raised:
        service.submit(
            object(),
            "session-1",
            {"query": "hello", "expected_assistant_message_id": "other"},
        )
    assert raised.value.status_code == 409

    streams.clear_live_run("session-1", "assistant-1")
    assert service.submit(object(), "session-1", {"query": "new"}) == {
        "success": True,
        "status": "new_run",
    }


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"query": "  \x00 "}, 400),
        ({"query": "x" * 10_001}, 400),
        ({"query": "ok", "delivery": "later"}, 400),
        ({"query": "ok", "steer_id": "invalid"}, 400),
        ({"query": "ok", "mentioned_items": "invalid"}, 400),
        ({"query": "ok", "mentioned_items": [None]}, 400),
    ],
)
def test_submit_steer_rejects_invalid_request_values(body, status):
    service, _streams = _service()
    with pytest.raises(SteerRequestError) as raised:
        service.submit(object(), "session-1", body)
    assert raised.value.status_code == status


def test_submit_steer_rejects_automation_and_queue_limit_counts_only_pending():
    automation, _ = _service(session=Session(kind="automation"))
    with pytest.raises(SteerRequestError) as raised:
        automation.submit(object(), "session-1", {"query": "hello"})
    assert raised.value.status_code == 403

    service, streams = _service()
    for index in range(11):
        streams.append_steer_events(
            "session-1",
            "assistant-1",
            [
                StreamEvent(
                    id=f"queued-{index}", content="pending", data={"delivery": "after"}
                )
            ],
        )
    streams.update_steer_event_data(
        "session-1", "assistant-1", "queued-0", {"consumed": True}
    )
    with pytest.raises(SteerRequestError, match="too many queued") as raised:
        service.submit(object(), "session-1", {"query": "overflow"})
    assert raised.value.status_code == 400


def test_live_run_verification_clears_completed_and_awaiting_input_markers():
    for message in (Message(is_completed=True), Message(run_state="awaiting_input")):
        service, streams = _service(message=message)
        assert (
            service.submit(object(), "session-1", {"query": "new"})["status"]
            == "new_run"
        )
        assert streams.get_live_run("session-1") == ("", "")


def test_list_promote_and_delete_pending_steer_items():
    service, streams = _service()
    steer_id = str(uuid4())
    service.submit(
        object(),
        "session-1",
        {
            "query": "follow up",
            "steer_id": steer_id,
            "mentioned_items": [{"id": "kb-1"}],
        },
    )
    listed = service.list_pending(object(), "session-1")
    assert listed["assistant_message_id"] == "assistant-1"
    assert listed["items"][0]["steer_id"] == steer_id
    promoted = service.promote(object(), "session-1", steer_id)
    assert promoted["delivery"] == "inject"
    deleted = service.delete(object(), "session-1", steer_id)
    assert deleted == {
        "success": True,
        "status": "deleted",
        "removed": True,
        "steer_id": steer_id,
    }
    assert service.list_pending(object(), "session-1")["items"] == []
    assert streams.get_steer_events("session-1", "assistant-1", 0)[0] == []


def test_promote_and_delete_report_already_injected_and_missing_items():
    service, streams = _service()
    streams.append_steer_events(
        "session-1",
        "assistant-1",
        [StreamEvent(id="consumed", data={"consumed": True})],
    )
    assert (
        service.promote(object(), "session-1", "consumed")["status"]
        == "already_injected"
    )
    result = service.delete(object(), "session-1", "consumed")
    assert result["status"] == "already_injected"
    assert result["removed"] is False
    with pytest.raises(SteerRequestError) as raised:
        service.promote(object(), "session-1", "missing")
    assert raised.value.status_code == 404
    assert service.delete(object(), "session-1", "missing")["removed"] is False


def test_steer_access_and_live_run_lookup_errors_are_not_collapsed_to_new_run():
    no_access, _ = _service(sessions_error=RuntimeError("not owner"))
    with pytest.raises(SteerRequestError) as raised:
        no_access.submit(object(), "session-1", {"query": "hello"})
    assert raised.value.status_code == 404

    message_error, _ = _service(messages_error=RuntimeError("database unavailable"))
    with pytest.raises(SteerRequestError) as raised:
        message_error.submit(object(), "session-1", {"query": "hello"})
    assert raised.value.status_code == 503


def test_submit_rebinds_message_when_live_run_changes_during_append():
    class HandoffStreams(MemoryStreamManager):
        def __init__(self):
            super().__init__()
            self.moved = False

        def append_steer_events(self, session_id, message_id, events):
            super().append_steer_events(session_id, message_id, events)
            if not self.moved:
                self.moved = True
                self.claim_live_run(session_id, "assistant-2", "request-2")

    service, streams = _service(streams=HandoffStreams())
    result = service.submit(object(), "session-1", {"query": "handoff"})
    assert result["status"] == "queued"
    assert result["assistant_message_id"] == "assistant-2"
    assert streams.get_steer_events("session-1", "assistant-1", 0)[0] == []
    assert (
        streams.get_steer_events("session-1", "assistant-2", 0)[0][0].content
        == "handoff"
    )
