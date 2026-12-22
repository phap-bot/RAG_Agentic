from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)
from rag_agentic.application.session_turn_messages import SessionTurnMessageService
from rag_agentic.models.memory import MemoryMessageCursor


def test_turn_message_service_creates_completed_user_and_incomplete_assistant():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    service = SessionTurnMessageService(repository)
    created_at = datetime(2026, 10, 2, 12, tzinfo=timezone.utc)

    turn = service.persist_turn_messages(
        "session-1",
        "Typed input",
        "request-1",
        assistant_message=ConversationMessage(
            "",
            "session-1",
            "assistant",
            "",
            request_id="request-1",
            created_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
        ),
        now=created_at,
    )

    user = repository.get_message("session-1", turn.user_message_id)
    assistant = repository.get_message("session-1", turn.assistant_message.id)
    assert user is not None and user.role == "user"
    assert user.content == "Typed input"
    assert user.request_id == "request-1"
    assert user.is_completed
    assert user.created_at == created_at
    assert assistant is not None and assistant.role == "assistant"
    assert assistant.content == ""
    assert not assistant.is_completed
    assert assistant.request_id == "request-1"
    assert assistant.created_at == created_at
    assert turn.created_user_message and turn.created_assistant_message
    engine.dispose()


def test_turn_message_service_reuses_preexisting_message_ids():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage("assistant-existing", "session-2", "assistant", "")
    )
    service = SessionTurnMessageService(repository)

    turn = service.persist_turn_messages(
        "session-2",
        "Ignored because user row already exists",
        "request-2",
        user_message_id="user-existing",
        assistant_message=ConversationMessage(
            "assistant-existing", "session-2", "assistant", ""
        ),
    )

    assert turn.user_message_id == "user-existing"
    assert turn.assistant_message.id == "assistant-existing"
    assert not turn.created_user_message
    assert not turn.created_assistant_message
    engine.dispose()


def test_assistant_creation_failure_rolls_back_only_new_user_message(monkeypatch):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    create = repository.create_message

    def fail_assistant(message):
        if message.role == "assistant":
            raise OSError("assistant insert failed")
        return create(message)

    monkeypatch.setattr(repository, "create_message", fail_assistant)
    service = SessionTurnMessageService(repository)

    with pytest.raises(OSError, match="assistant insert failed"):
        service.persist_turn_messages("session-3", "Question", "request-3")

    assert repository.list_session_messages_after_cursor(
        "session-3", MemoryMessageCursor(), 10
    ) == []
    engine.dispose()


def test_bad_assistant_scope_rolls_back_new_user_message():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    service = SessionTurnMessageService(repository)

    with pytest.raises(ValueError, match="assistant placeholder"):
        service.persist_turn_messages(
            "session-4",
            "Question",
            "request-4",
            assistant_message=ConversationMessage(
                "", "wrong-session", "assistant", ""
            ),
        )

    assert repository.list_session_messages_after_cursor(
        "session-4", MemoryMessageCursor(), 10
    ) == []
    engine.dispose()
