from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.message import MessageRepository, metadata, messages
from rag_agentic.models.memory import MemoryMessageCursor


def test_session_message_cursor_keeps_timestamp_ties_and_excludes_deleted_rows():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    sessions = sessionmaker(engine)
    start = datetime(2025, 2, 3, tzinfo=timezone.utc)
    with sessions.begin() as session:
        session.execute(
            insert(messages),
            [
                {"id": "a", "session_id": "s1", "role": "user", "content": "first", "created_at": start, "deleted_at": None},
                {"id": "b", "session_id": "s1", "role": "assistant", "content": "reply", "created_at": start, "deleted_at": None},
                {"id": "c", "session_id": "s1", "role": "user", "content": "second", "created_at": start, "deleted_at": None},
                {
                    "id": "d",
                    "session_id": "s1",
                    "role": "user",
                    "content": "later",
                    "created_at": start + timedelta(seconds=1),
                    "deleted_at": None,
                },
                {
                    "id": "e",
                    "session_id": "s1",
                    "role": "user",
                    "content": "deleted",
                    "created_at": start + timedelta(seconds=2),
                    "deleted_at": start + timedelta(seconds=3),
                },
                {"id": "f", "session_id": "s2", "role": "user", "content": "other", "created_at": start, "deleted_at": None},
            ],
        )

    repository = MessageRepository(sessions)
    page = repository.list_session_messages_after_cursor("s1", MemoryMessageCursor(), 3)
    assert [message.id for message in page] == ["a", "b", "c"]
    assert [message.id for message in repository.list_session_messages_after_cursor(
        "s1", MemoryMessageCursor(start, "b"), 10
    )] == ["c", "d"]
    assert [message.id for message in repository.list_session_messages_after_cursor(
        "s1", MemoryMessageCursor(start, "c"), 1
    )] == ["d"]
    assert repository.list_session_messages_after_cursor("missing", MemoryMessageCursor(), 10) == []
    before = repository.list_session_messages_before_time("s1", start + timedelta(seconds=1), 2)
    assert [message.id for message in before] == ["b", "c"]
    engine.dispose()
