from datetime import datetime, timezone
import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.knowledge_qa_finalization import (
    KnowledgeQATurnFinalizer,
    publish_fallback_answer,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
    metadata,
)
from rag_agentic.application.memory_extraction_runtime import register_sql_memory_extraction_runtime
from rag_agentic.application.repository.memory import metadata as memory_metadata
from rag_agentic.application.repository.model_usage import metadata as usage_metadata, tenants
from rag_agentic.models.memory import MemoryScope
from rag_agentic.models.rerank_passage import PassageSource
from sqlalchemy import insert


class _Executor:
    def __init__(self):
        self.handlers = {}
        self.enqueued = []

    def register_handler(self, task_type, handler):
        self.handlers[task_type] = handler

    def enqueue(self, task):
        self.enqueued.append(task)


class _ModelService:
    def get_chat_model(self, _tenant_id, _model_id):
        raise AssertionError("task scheduling must not call the model")

    def list_models(self, _tenant_id):
        return []


def test_finalizer_persists_complete_answer_and_references_before_memory_effects():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    created_at = datetime(2026, 9, 29, 10, tzinfo=timezone.utc)
    repository.create_message(
        ConversationMessage(
            "assistant-1", "session-1", "assistant", "", "request-1", created_at=created_at
        )
    )

    class MemoryEffects:
        def __init__(self):
            self.calls = []

        def after_assistant_message_saved(
            self, scope, session_id, message_id, chat_model_id, references, *, language=""
        ):
            persisted = repository.get_message(session_id, message_id)
            self.calls.append((scope, persisted.is_completed, persisted.content, chat_model_id, references, language))

    memory = MemoryEffects()
    finalizer = KnowledgeQATurnFinalizer(repository, memory)
    chat = ChatManage(
        session_id="session-1",
        message_id="assistant-1",
        chat_model_id="chat-model",
        language="English",
        memory_scope=MemoryScope(7, "principal:alice"),
        merge_result=[
            SearchHit(
                id="chunk-1",
                passage=PassageSource("source text"),
                score=0.82,
                knowledge_id="doc-1",
                knowledge_base_id="kb-1",
                knowledge_title="Runbook",
                chunk_index=3,
            )
        ],
    )
    event = ChatCompletionStreamEvent(
        "answer-1", "final_answer", "session-1", content="Completed answer", done=True
    )

    finalizer(chat, event)

    persisted = repository.get_message("session-1", "assistant-1")
    assert persisted is not None
    assert persisted.content == "Completed answer"
    assert persisted.is_completed
    assert persisted.model_id == "chat-model"
    assert persisted.knowledge_references[0]["knowledge_id"] == "doc-1"
    assert persisted.knowledge_references[0]["knowledge_title"] == "Runbook"
    assert len(memory.calls) == 1
    assert memory.calls[0][0] == MemoryScope(7, "principal:alice")
    assert memory.calls[0][1:4] == (True, "Completed answer", "chat-model")
    assert memory.calls[0][5] == "English"
    engine.dispose()


def test_finalizer_indexes_chat_history_after_assistant_answer_is_persisted():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage("assistant-history", "session-history", "assistant", "")
    )

    class HistoryIndex:
        def __init__(self):
            self.calls = []

        def index_completed_turn(self, tenant_id, user_query, answer, message_id, session_id):
            persisted = repository.get_message(session_id, message_id)
            self.calls.append((tenant_id, user_query, answer, persisted.content, persisted.is_completed))
            return True

    history = HistoryIndex()
    finalizer = KnowledgeQATurnFinalizer(repository, conversation_history=history)
    chat = ChatManage(
        tenant_id=7,
        query="Original question",
        session_id="session-history",
        message_id="assistant-history",
        chat_model_id="chat-model",
    )

    finalizer(
        chat,
        ChatCompletionStreamEvent(
            "answer-history", "final_answer", "session-history", content="Completed answer", done=True
        ),
    )

    assert history.calls == [(7, "Original question", "Completed answer", "Completed answer", True)]
    engine.dispose()


def test_finalizer_integrates_sql_message_affinity_and_extraction_queue():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    memory_metadata.create_all(engine)
    usage_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as db:
        db.execute(
            insert(tenants).values(
                id=1,
                memory_config={
                    "enabled": True,
                    "write_mode": "auto",
                    "extract_delay_seconds": 30,
                    "extract_min_interval_seconds": 60,
                },
            )
        )

    executor = _Executor()
    runtime = register_sql_memory_extraction_runtime(executor, sessions, _ModelService())
    repository = MessageRepository(sessions)
    repository.create_message(
        ConversationMessage("assistant-2", "session-2", "assistant", "")
    )
    finalizer = KnowledgeQATurnFinalizer(repository, runtime)
    chat = ChatManage(
        session_id="session-2",
        message_id="assistant-2",
        chat_model_id="chat-model",
        memory_scope=MemoryScope(1, "alice"),
        merge_result=[
            SearchHit(
                "chunk-2",
                PassageSource("source text"),
                0.9,
                knowledge_id="doc-2",
                knowledge_base_id="kb-2",
                knowledge_title="Operations guide",
            )
        ],
    )

    finalizer(
        chat,
        ChatCompletionStreamEvent(
            "answer-2", "final_answer", "session-2", content="Stored response", done=True
        ),
    )

    stored = repository.get_message("session-2", "assistant-2")
    assert stored is not None and stored.is_completed
    assert runtime.document_affinity(MemoryScope(1, "alice"), ["doc-2"]) == {"doc-2": 1}
    assert len(executor.enqueued) == 1
    payload = json.loads(executor.enqueued[0].payload)
    assert payload["session_id"] == "session-2"
    assert payload["message_id"] == "assistant-2"
    engine.dispose()


def test_fallback_answer_is_persisted_before_fallback_terminal_event():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    repository = MessageRepository(sessionmaker(engine))
    repository.create_message(
        ConversationMessage("assistant-fallback", "session-fallback", "assistant", "")
    )
    finalizer = KnowledgeQATurnFinalizer(repository)
    bus = object()
    chat = ChatManage(
        session_id="session-fallback",
        message_id="assistant-fallback",
        chat_model_id="chat-model",
        event_bus=bus,
    )
    emitted = []

    event = publish_fallback_answer(
        chat,
        "No matching knowledge found.",
        lambda actual_bus, item: emitted.append(
            (actual_bus, item, repository.get_message(chat.session_id, chat.message_id))
        ),
        finalize_turn=finalizer,
    )

    assert chat.chat_response == {"content": "No matching knowledge found."}
    assert event.data["is_fallback"] is True
    assert event.done
    assert emitted[0][0] is bus
    assert emitted[0][1] is event
    assert emitted[0][2].content == event.content
    assert emitted[0][2].is_completed
    assert emitted[0][2].is_fallback
    engine.dispose()
