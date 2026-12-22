from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)


def test_message_repository_create_read_update_persists_answer_references():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    created_at = datetime(2026, 9, 29, 10, tzinfo=timezone.utc)
    message = repository.create_message(
        ConversationMessage(
            id="assistant-1",
            session_id="session-1",
            role="assistant",
            content="",
            request_id="request-1",
            model_id="chat-model",
            created_at=created_at,
        )
    )
    assert message.created_at == created_at
    assert not message.is_completed

    repository.update_message(
        ConversationMessage(
            id="assistant-1",
            session_id="session-1",
            role="assistant",
            content="Answer",
            request_id="request-1",
            knowledge_references=(
                {"knowledge_id": "doc-1", "knowledge_base_id": "kb-1", "knowledge_title": "Runbook"},
            ),
            is_completed=True,
            is_fallback=True,
            model_id="chat-model",
            created_at=created_at,
        )
    )

    stored = repository.get_message("session-1", "assistant-1")
    assert stored is not None
    assert stored.content == "Answer"
    assert stored.is_completed
    assert stored.is_fallback
    assert stored.knowledge_references == (
        {"knowledge_id": "doc-1", "knowledge_base_id": "kb-1", "knowledge_title": "Runbook"},
    )
    assert stored.model_id == "chat-model"
    assert repository.get_message("other-session", "assistant-1") is None


def test_message_repository_update_is_fenced_by_session_id():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage("assistant-1", "session-1", "assistant", "Original")
    )

    repository.update_message(
        ConversationMessage("assistant-1", "session-2", "assistant", "Cross-session")
    )

    stored = repository.get_message("session-1", "assistant-1")
    assert stored is not None and stored.content == "Original"
    assert repository.get_message("session-2", "assistant-1") is None


def test_message_repository_soft_delete_is_fenced_by_session_id():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage("user-1", "session-1", "user", "Question")
    )

    assert not repository.delete_message("session-2", "user-1")
    assert repository.get_message("session-1", "user-1") is not None
    assert repository.delete_message("session-1", "user-1")
    assert repository.get_message("session-1", "user-1") is None
    assert not repository.delete_message("session-1", "user-1")
    engine.dispose()


def test_message_repository_persists_user_metadata_without_private_attachment_fields():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage(
            "user-metadata",
            "session-metadata",
            "user",
            "Question",
            mentioned_items=({"id": "kb-1", "name": "Guide", "type": "knowledge_base"},),
            images=({"url": "storage://image", "caption": "Chart", "private": "ignored"},),
            attachments=(
                {
                    "id": "file-1",
                    "file_name": "report.pdf",
                    "file_type": ".pdf",
                    "file_size": 1024,
                    "url": "storage://private",
                    "status": "transient",
                },
            ),
            channel="web",
            execution_context={
                "web_search_enabled": True,
                "locale": "vi-VN",
                "api_key": "must-not-persist",
            },
        )
    )

    stored = repository.get_message("session-metadata", "user-metadata")

    assert stored is not None
    assert stored.mentioned_items == (
        {"id": "kb-1", "name": "Guide", "type": "knowledge_base"},
    )
    assert stored.images == ({"url": "storage://image", "caption": "Chart"},)
    assert stored.attachments == (
        {
            "id": "file-1",
            "file_name": "report.pdf",
            "file_type": ".pdf",
            "file_size": 1024,
        },
    )
    assert stored.channel == "web"
    assert stored.execution_context == {"web_search_enabled": True, "locale": "vi-VN"}
    engine.dispose()
