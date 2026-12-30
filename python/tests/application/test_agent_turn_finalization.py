from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import pytest

from rag_agentic.agent.engine import AgentTurnResult
from rag_agentic.application.agent_turn_finalization import AgentTurnFinalizer
from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)
from rag_agentic.models.agent import AgentState, AgentStep
from rag_agentic.models.api import Message, TokenUsage


def test_agent_turn_finalizer_persists_completed_state_before_acknowledging_notices():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage(
            "assistant-1",
            "session-1",
            "assistant",
            "",
            request_id="request-1",
            model_id="agent-model",
        )
    )

    state = AgentState(
        is_complete=True,
        final_answer="Agent answer",
        turn_usage=TokenUsage(prompt_tokens=12, completion_tokens=5, total_tokens=17),
    )
    step = AgentStep(iteration=1, thought="Used evidence", background_seen_ids=["notice-1"])
    turn = AgentTurnResult(state, [], completion_steps=[step])
    request = AgentTurnRequest(
        messages=(Message(role="user", content="Question"),),
        caller_tenant_id=7,
        session_id="session-1",
        message_id="assistant-1",
    )

    class Inbox:
        def __init__(self):
            self.acked = []

        def ack(self, session, notice_ids):
            saved = repository.get_message(session.session_id, "assistant-1")
            assert saved is not None and saved.is_completed
            self.acked.append((session.tenant_id, session.session_id, list(notice_ids)))

        def push(self, _session, _notice):
            raise AssertionError("push is not expected during finalization")

        def pending(self, _session):
            return []

        def clear(self, _session):
            raise AssertionError("clear is not expected during finalization")

    inbox = Inbox()
    AgentTurnFinalizer(repository, background_inbox=inbox)(request, turn, duration_ms=321)

    saved = repository.get_message("session-1", "assistant-1")
    assert saved is not None
    assert saved.content == "Agent answer"
    assert saved.is_completed
    assert saved.agent_steps[0]["background_seen_ids"] == ["notice-1"]
    assert saved.agent_duration_ms == 321
    assert saved.usage == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
        "cached_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "cache_miss_tokens": 0,
        "cache_reported": False,
        "cache_status": "",
        "context_token_scale": 0.0,
    }
    assert inbox.acked == [(7, "session-1", ["notice-1"])]
    engine.dispose()


def test_agent_turn_finalizer_rejects_suspended_turn_without_acknowledging():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(ConversationMessage("assistant-1", "session-1", "assistant", ""))
    state = AgentState(is_complete=False, suspended=object())
    turn = AgentTurnResult(state, [])
    request = AgentTurnRequest(
        messages=(Message(role="user", content="Question"),),
        caller_tenant_id=7,
        session_id="session-1",
        message_id="assistant-1",
    )

    with pytest.raises(ValueError, match="completed, non-suspended"):
        AgentTurnFinalizer(repository)(request, turn)

    saved = repository.get_message("session-1", "assistant-1")
    assert saved is not None and not saved.is_completed
    engine.dispose()
