import json
from threading import Event
from time import monotonic, sleep

from rag_agentic.agent.hostreview import (
    MAX_ACTION_BYTES,
    HostActionRequest,
    HostReviewer,
    ScriptFact,
    TargetFact,
    Turn,
    action_of,
    current_turn_too_long,
    parse_assessment,
    review_reason,
    split_transcript,
)
from rag_agentic.models.api import ChatResponse, REASONING_OFF


class FakeMessages:
    def __init__(self, rows=None, error=None):
        self.rows = rows or []
        self.error = error
        self.calls = []

    def get_recent_user_messages(self, session_id, limit):
        self.calls.append((session_id, limit))
        if self.error:
            raise self.error
        return self.rows


class FakeModel:
    def __init__(self, content=None, *, error=None, tool_calls=None, delay=0):
        self.content = content
        self.error = error
        self.tool_calls = tool_calls or []
        self.delay = delay
        self.calls = []

    def chat(self, messages, options=None, *, cancellation_event=None):
        self.calls.append((messages, options, cancellation_event))
        deadline = monotonic() + self.delay
        while monotonic() < deadline:
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("request cancelled")
            sleep(0.005)
        if self.error:
            raise self.error
        return ChatResponse(content=self.content or "", tool_calls=self.tool_calls)


def allow(risk="low", authorization="high"):
    return json.dumps({
        "risk_level": risk,
        "user_authorization": authorization,
        "outcome": "allow",
        "rationale": "the requested file may be removed",
    })


def request(**changes):
    values = {
        "session_id": "s1",
        "tool": "shell_exec",
        "command": "rm /Users/dev/Desktop/a.txt",
        "reason": "delete",
        "grant_path": "/Users/dev/Desktop",
        "grant_kind": "directory",
        "grant_access": "write",
        "targets_complete": True,
    }
    values.update(changes)
    return HostActionRequest(**values)


def current_turn(content="delete a.txt on my desktop"):
    return Turn("s1", "r1"), FakeMessages([{"request_id": "r1", "content": content}])


def test_review_uses_isolated_model_call_with_thinking_disabled():
    turn, transcript = current_turn()
    model = FakeModel(allow())

    verdict = HostReviewer(model, transcript).review(turn, request())

    assert verdict.approved
    assert verdict.risk_level == "low"
    messages, options, _ = model.calls[0]
    assert [message.role for message in messages] == ["system", "user"]
    assert options.isolated is True
    assert options.tools == []
    assert options.reasoning_effort == REASONING_OFF
    assert options.max_completion_tokens == 4096
    assert options.prompt_cache_key == "host-review:s1"
    assert transcript.calls == [("s1", 20)]


def test_review_prompt_contains_current_turn_and_only_bounded_earlier_context():
    turn = Turn("s1", "r1")
    transcript = FakeMessages([
        {"request_id": f"old-{i}", "content": f"older {i}"} for i in range(8)
    ] + [{"request_id": "r1", "content": "delete that file"}])
    model = FakeModel(allow())
    HostReviewer(model, transcript).review(turn, request())

    payload = json.loads(model.calls[0][0][1].content)
    assert payload["current_turn_user_messages"] == ["delete that file"]
    assert payload["earlier_user_messages"] == ["older 4", "older 5", "older 6", "older 7"]
    assert payload["action"]["review_reason"] == "delete_outside"
    assert payload["action"]["grant"] == {
        "path": "/Users/dev/Desktop", "kind": "directory", "access": "write"
    }


def test_action_uses_hidden_delete_name_and_separates_program_stdin():
    action = action_of(request(
        hidden=True,
        stdin="print('rm /outside')",
        stdin_is_program=True,
        env={"LANG": "C"},
        targets=[TargetFact(path="/tmp/a", type="file", size=4)],
        scripts=[ScriptFact(path="/workspace/run.py", content="print('ok')")],
    ))
    assert review_reason(request(reason="delete", hidden=True)) == "hidden_delete"
    assert action["stdin_as_program"] == "print('rm /outside')"
    assert "stdin" not in action
    assert action["targets"] == [{"path": "/tmp/a", "type": "file", "size": 4}]
    assert action["scripts"] == [{"path": "/workspace/run.py", "content": "print('ok')"}]


def test_reviewer_fails_closed_before_model_when_current_turn_is_missing():
    model = FakeModel(allow())
    reviewer = HostReviewer(model, FakeMessages([{"request_id": "old", "content": "delete it"}]))

    verdict = reviewer.review(Turn("s1", "r1"), request())

    assert not verdict.approved
    assert "this turn" in verdict.reason
    assert model.calls == []


def test_reviewer_refuses_unavailable_evidence_and_oversized_actions():
    turn, transcript = current_turn()
    model = FakeModel(allow())
    assert not HostReviewer(model, transcript).review(turn, request(targets_complete=False)).approved
    assert not HostReviewer(model, transcript).review(turn, request(scripts_incomplete=True)).approved
    assert not HostReviewer(model, transcript).review(
        turn, request(command="x" * (MAX_ACTION_BYTES + 1))
    ).approved
    assert model.calls == []


def test_reviewer_checks_byte_limits_and_query_failure():
    assert current_turn_too_long(["é" * 33000])
    turn = Turn("s1", "r1")
    verdict = HostReviewer(FakeModel(allow()), FakeMessages(error=RuntimeError("db unavailable"))).review(
        turn, request()
    )
    assert "db unavailable" in verdict.reason


def test_parser_requires_one_standalone_json_object_and_valid_fields():
    assert parse_assessment('```json\n{"outcome":"allow","risk_level":" LOW "}\n```').outcome == "allow"
    assert parse_assessment('{"outcome":"allow"}\nextra').failure == "auto review did not return valid JSON"
    assert parse_assessment('{"outcome":"allow"}{"outcome":"deny"}').failure == "auto review did not return valid JSON"
    assert parse_assessment('{"outcome":4}').failure == "auto review did not return valid JSON"
    assert parse_assessment('{"risk_level":"low"}').failure == "auto review returned no outcome"


def test_risk_and_authorization_thresholds_cannot_be_overridden_by_rationale():
    turn, transcript = current_turn()
    model = FakeModel(allow(risk="high", authorization="high"))
    verdict = HostReviewer(model, transcript).review(turn, request())
    assert not verdict.approved
    assert verdict.reason == "auto review judged the risk too high"
    assert verdict.risk_level == "high"

    denied = parse_assessment(json.dumps({
        "risk_level": "low", "user_authorization": "high", "outcome": "deny", "rationale": "not needed"
    })).verdict()
    assert not denied.approved
    assert denied.reason == "not needed"


def test_reviewer_refuses_tool_calls_and_model_errors():
    turn, transcript = current_turn()
    tool_model = FakeModel(allow(), tool_calls=[object()])
    verdict = HostReviewer(tool_model, transcript).review(turn, request())
    assert verdict.reason == "auto review tried to call a tool, which is not allowed"

    error_model = FakeModel(error=RuntimeError("provider down"))
    verdict = HostReviewer(error_model, transcript).review(turn, request())
    assert verdict.reason == "auto review failed: provider down"


def test_timeout_and_turn_cancellation_cancel_the_isolated_model_request():
    turn, transcript = current_turn()
    model = FakeModel(allow(), delay=0.15)
    verdict = HostReviewer(model, transcript, timeout=0.02).review(turn, request())
    assert verdict.reason == "auto review timed out"
    assert model.calls[0][2].is_set()

    cancellation = Event()
    model = FakeModel(allow(), delay=0.15)
    cancellation.set()
    verdict = HostReviewer(model, transcript, timeout=1).review(
        turn, request(), cancellation_event=cancellation
    )
    assert verdict.reason == "the turn was stopped"


def test_transcript_split_truncates_only_earlier_messages_by_codepoint():
    current, earlier = split_transcript(
        [{"request_id": "old", "content": "你" * 2001}, {"request_id": "r1", "content": "current"}],
        "r1",
    )
    assert current == ["current"]
    assert len(earlier[0]) == 2001
    assert earlier[0].endswith("…")

\n