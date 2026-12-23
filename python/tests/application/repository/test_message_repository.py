from datetime import datetime, timezone

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
    messages,
    sessions,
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


def test_message_repository_links_and_resolves_chat_history_knowledge_ids():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    session_factory = sessionmaker(engine)
    with session_factory.begin() as session:
        session.execute(
            insert(sessions),
            [
                {"id": "live", "tenant_id": 1, "title": "Live chat", "kind": "", "user_id": "alice", "deleted_at": None},
                {"id": "deleted", "tenant_id": 1, "title": "Deleted chat", "kind": "", "user_id": "alice", "deleted_at": datetime.now(timezone.utc)},
            ],
        )
    repository = MessageRepository(session_factory)
    repository.create_message(
        ConversationMessage("assistant-live", "live", "assistant", "Answer", request_id="r1")
    )
    repository.create_message(
        ConversationMessage("assistant-deleted", "deleted", "assistant", "Old answer", request_id="r2")
    )

    assert repository.update_message_knowledge_id("assistant-live", "knowledge-live")
    assert repository.update_message_knowledge_id("assistant-deleted", "knowledge-deleted")
    assert not repository.update_message_knowledge_id("missing", "knowledge-missing")

    stored = repository.get_message("live", "assistant-live")
    matches = repository.get_messages_by_knowledge_ids(
        ["knowledge-live", "knowledge-deleted", "knowledge-live", ""]
    )
    assert stored is not None and stored.knowledge_id == "knowledge-live"
    assert [(item.id, item.session_title, item.knowledge_id) for item in matches] == [
        ("assistant-live", "Live chat", "knowledge-live")
    ]
    assert repository.get_messages_by_knowledge_ids([]) == []
    engine.dispose()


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


def test_conversation_search_is_tenant_owner_kind_and_deleted_row_scoped():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    session_factory = sessionmaker(engine)
    created = datetime(2025, 8, 9, tzinfo=timezone.utc)
    with session_factory.begin() as session:
        session.execute(
            insert(sessions),
            [
                {"id": "owned", "tenant_id": 1, "title": "My chat", "kind": "", "user_id": "alice", "deleted_at": None},
                {"id": "legacy", "tenant_id": 1, "title": "Legacy chat", "kind": "", "user_id": None, "deleted_at": None},
                {"id": "other-user", "tenant_id": 1, "title": "Private", "kind": "", "user_id": "bob", "deleted_at": None},
                {"id": "other-tenant", "tenant_id": 2, "title": "Elsewhere", "kind": "", "user_id": "alice", "deleted_at": None},
                {"id": "delegated", "tenant_id": 1, "title": "Delegated", "kind": "agent_delegated", "user_id": "alice", "deleted_at": None},
                {"id": "deleted-session", "tenant_id": 1, "title": "Deleted", "kind": "", "user_id": "alice", "deleted_at": created},
            ],
        )
        session.execute(
            insert(messages),
            [
                {"id": "q1", "session_id": "owned", "role": "user", "content": "100% exact", "request_id": "r1", "created_at": created},
                {"id": "a1", "session_id": "owned", "role": "assistant", "content": "The answer", "request_id": "r1", "created_at": created},
                {"id": "legacy-hit", "session_id": "legacy", "role": "user", "content": "100% legacy", "request_id": "r2", "created_at": created},
                {"id": "bob-hit", "session_id": "other-user", "role": "user", "content": "100% private", "request_id": "r3", "created_at": created},
                {"id": "tenant-hit", "session_id": "other-tenant", "role": "user", "content": "100% tenant", "request_id": "r4", "created_at": created},
                {"id": "delegated-hit", "session_id": "delegated", "role": "user", "content": "100% delegated", "request_id": "r5", "created_at": created},
                {"id": "deleted-hit", "session_id": "deleted-session", "role": "user", "content": "100% deleted", "request_id": "r6", "created_at": created},
            ],
        )
    repository = MessageRepository(session_factory)

    found = repository.search_messages_by_keyword(1, "alice", "100%", 20)
    owned = repository.owned_session_ids(1, "alice", ["owned", "legacy", "other-user", "other-tenant"])
    partners = repository.get_messages_by_request_ids("owned", ["r1"])

    assert {message.id for message in found} == {"q1", "legacy-hit"}
    assert {message.session_id for message in found} == {"owned", "legacy"}
    assert owned == {"owned", "legacy"}
    assert {message.id for message in partners} == {"q1", "a1"}
    assert all(message.session_title == "My chat" for message in partners)
    engine.dispose()
