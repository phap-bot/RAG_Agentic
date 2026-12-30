from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)
from rag_agentic.application.session_agent import AgentSessionService
from rag_agentic.application.session_turn_lease import SessionTurnLeaseCoordinator
from rag_agentic.application.session_turn_messages import SessionTurnMessageService
from rag_agentic.models.api import Message


def test_agent_session_persists_turn_rows_inside_lease_before_dispatch():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    timeline = []

    class AgentTurns:
        def run_turn(self, request, **kwargs):
            timeline.append(
                (
                    "dispatch",
                    request.user_message_id,
                    request.message_id,
                    request.turn_lease_held,
                )
            )
            assert kwargs["context"] == "leased-context"
            assert request.messages[-1].content == "Typed question"
            assert (
                repository.get_message(request.session_id, request.user_message_id)
                is not None
            )
            assistant = repository.get_message(request.session_id, request.message_id)
            assert assistant is not None and not assistant.is_completed
            return "agent-result"

    class Leases:
        def reject_send_if_rewinding(self, *_args):
            timeline.append(("rewind-check", "session-agent"))

        def hold_sandbox_turn(self, *_args, **_kwargs):
            timeline.append(("sandbox-hold", "session-agent"))
            return "leased-context", lambda: timeline.append(
                ("release", "session-agent")
            )

    request = AgentTurnRequest(
        messages=(Message(role="user", content="What is in this report?"),),
        caller_tenant_id=23,
        session_id="session-agent",
        request_id="request-agent",
        sandbox_config_id="sandbox-config",
    )
    service = AgentSessionService(
        AgentTurns(),
        SessionTurnMessageService(repository),
        turn_leases=Leases(),
    )

    def on_turn_ready(prepared_request):
        timeline.append(("turn-ready", prepared_request.message_id))
        assert (
            repository.get_message(
                prepared_request.session_id, prepared_request.user_message_id
            )
            is not None
        )
        assistant = repository.get_message(
            prepared_request.session_id, prepared_request.message_id
        )
        assert assistant is not None and not assistant.is_completed

    result = service.run_request(
        "request-context",
        request,
        user_content="Typed question",
        user_message=ConversationMessage(
            "",
            "session-agent",
            "user",
            "Typed question",
            channel="web",
            execution_context={"web_search_enabled": True},
        ),
        on_turn_ready=on_turn_ready,
    )

    assert result == "agent-result"
    assert [item[0] for item in timeline] == [
        "rewind-check",
        "sandbox-hold",
        "turn-ready",
        "dispatch",
        "release",
    ]
    assert timeline[2][1]
    assert timeline[3][1] and timeline[3][2] and timeline[3][3] is True
    assistant = repository.get_message("session-agent", timeline[3][2])
    user = repository.get_message("session-agent", timeline[3][1])
    assert (
        assistant is not None
        and assistant.role == "assistant"
        and not assistant.is_completed
    )
    assert user is not None and user.content == "Typed question"
    assert user.channel == "web"
    assert user.execution_context == {"web_search_enabled": True}
    engine.dispose()


def test_agent_session_releases_lease_when_dispatch_fails():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    calls = []

    class Gate:
        def hold_send(self, _session_id):
            calls.append("hold")
            return lambda: calls.append("release")

        def rewind_held(self, _session_id):
            return False

    class AgentTurns:
        def run_turn(self, _request, **_kwargs):
            calls.append("dispatch")
            raise RuntimeError("agent failed")

    request = AgentTurnRequest(
        messages=(Message(role="user", content="Question"),),
        caller_tenant_id=23,
        session_id="session-failure",
        request_id="request-failure",
    )
    service = AgentSessionService(
        AgentTurns(),
        SessionTurnMessageService(repository),
        turn_leases=SessionTurnLeaseCoordinator(Gate()),
    )

    try:
        service.run_request("context", request)
    except RuntimeError as exc:
        assert str(exc) == "agent failed"
    else:
        raise AssertionError("agent dispatch error should propagate")

    assert calls == ["hold", "dispatch", "release"]
    engine.dispose()


def test_agent_session_rolls_back_turn_rows_when_live_run_claim_fails():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))

    class AgentTurns:
        def run_turn(self, *_args, **_kwargs):
            raise AssertionError("engine must not run without a live marker")

    request = AgentTurnRequest(
        messages=(Message(role="user", content="Question"),),
        caller_tenant_id=23,
        session_id="session-claim-failure",
        request_id="request-claim-failure",
        message_id="assistant-claim-failure",
    )
    service = AgentSessionService(AgentTurns(), SessionTurnMessageService(repository))
    persisted_ids = []

    def fail_claim(prepared):
        persisted_ids.append((prepared.user_message_id, prepared.message_id))
        raise RuntimeError("live marker unavailable")

    try:
        service.run_request(
            "context",
            request,
            on_turn_ready=fail_claim,
        )
    except RuntimeError as exc:
        assert str(exc) == "live marker unavailable"
    else:
        raise AssertionError("live marker failure should propagate")

    user_id, assistant_id = persisted_ids[0]
    assert repository.get_message("session-claim-failure", user_id) is None
    assert repository.get_message("session-claim-failure", assistant_id) is None
    engine.dispose()
