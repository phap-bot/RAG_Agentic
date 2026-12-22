from datetime import datetime, timedelta, timezone
import json
from threading import Event
from types import SimpleNamespace

from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.image_task_lifecycle import RetryMetadata
from rag_agentic.application.memory_extraction_runtime import register_sql_memory_extraction_runtime
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.repository.memory import metadata as memory_metadata
from rag_agentic.application.repository.message import messages, metadata as message_metadata
from rag_agentic.application.repository.model_usage import metadata as usage_metadata, tenants
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.memory import MemoryDocAffinity, MemoryItem, MemoryScope
from rag_agentic.transport.memory_extraction_task import memory_extraction_task
from rag_agentic.transport.sync_task import TaskExecutionContext


def test_sql_runtime_schedules_every_auto_turn_once_and_persists_follow_up_sessions():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    memory_metadata.create_all(engine)
    usage_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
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
    scope = MemoryScope(1, "alice")
    assert runtime.schedule_extraction(
        scope, "session-1", "assistant-1", "chat-model", language="English"
    )
    assert not runtime.schedule_extraction(
        scope, "session-2", "assistant-2", "chat-model", language="English"
    )
    assert len(executor.enqueued) == 1
    task = executor.enqueued[0]
    payload = json.loads(task.payload)
    assert payload == {
        "tenant_id": 1,
        "subject_id": "alice",
        "session_id": "session-1",
        "message_id": "assistant-1",
        "chat_model_id": "chat-model",
        "language": "English",
    }
    assert task.options.process_in_seconds == 30
    assert runtime.repository.has_pending_extraction(scope)
    runtime.after_delegated_turn_saved(
        SimpleNamespace(scope=SimpleNamespace(tenant_id=1, user_id="alice")),
        SimpleNamespace(session_id="session-3", assistant_message_id="assistant-3"),
        SimpleNamespace(
            state=SimpleNamespace(
                knowledge_refs=[
                    SimpleNamespace(
                        knowledge_id="doc-1",
                        knowledge_base_id="kb-1",
                        knowledge_title="Runbook",
                    ),
                    SimpleNamespace(
                        knowledge_id="doc-1",
                        knowledge_base_id="kb-1",
                        knowledge_title="Runbook",
                    ),
                ]
            )
        ),
    )
    assert runtime.document_affinity(scope, ["doc-1"]) == {"doc-1": 1}
    engine.dispose()


class _Executor:
    def __init__(self):
        self.handlers = {}
        self.enqueued = []

    def register_handler(self, task_type, handler):
        self.handlers[task_type] = handler

    def enqueue(self, task):
        self.enqueued.append(task)


class _Model:
    def chat(self, _messages, _options):
        return ChatResponse(
            content='{"memories":[{"action":"add","kind":"fact","topic":"database",'
            '"content":"Uses PostgreSQL","source":1}],'
            '"topics":["PostgreSQL","PostgreSQL","PostgreSQL"]}'
        )


class _ModelService:
    def get_chat_model(self, tenant_id, model_id):
        assert tenant_id == 1
        assert model_id == "extract-model"
        return _Model()

    def list_models(self, tenant_id):
        assert tenant_id == 1
        return [
            {
                "id": "extract-model",
                "type": "KnowledgeQA",
                "status": "active",
                "default_for": ["Utility"],
            }
        ]

    def get_embedding_model(self, tenant_id, model_id):
        assert tenant_id == 1
        assert model_id == "memory-embed"
        return _EmbeddingModel()


class _EmbeddingModel:
    def embed(self, _text, *, cancellation_event=None):
        return [1.0, 0.0]


def test_sql_runtime_registers_task_and_loads_tenant_config_and_model():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    memory_metadata.create_all(engine)
    message_metadata.create_all(engine)
    usage_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(tenants).values(
                id=1,
                memory_config={
                    "enabled": True,
                    "write_mode": "auto",
                    "max_items": 80,
                    "embedding_model_id": "memory-embed",
                },
            )
        )
        session.execute(
            insert(messages).values(
                id="user-1",
                session_id="chat-1",
                role="user",
                content="We use PostgreSQL",
                created_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
            )
        )

    executor = _Executor()
    runtime = register_sql_memory_extraction_runtime(
        executor,
        sessions,
        _ModelService(),
    )
    scope = MemoryScope(1, "alice")
    runtime.repository.ensure_subject(scope)
    _, scheduled = runtime.repository.enqueue_pending_session(
        scope, "chat-1", timedelta(minutes=5)
    )
    assert scheduled

    executor.handlers["memory:extract"](
        TaskExecutionContext(Event(), RetryMetadata(0, 2), None),
        memory_extraction_task(
            {
                "tenant_id": 1,
                "subject_id": "alice",
                "session_id": "chat-1",
                "message_id": "assistant-1",
            }
        ),
    )

    rows, total = runtime.repository.list_items(scope, status="active")
    assert total == 2
    assert {row.content for row in rows} == {"Uses PostgreSQL", "PostgreSQL"}
    subject = runtime.repository.get_subject(scope)
    assert subject is not None
    assert subject.consolidated_at is not None
    assert "PostgreSQL" in subject.block_text
    topic = runtime.repository.top_topics(scope)[0]
    assert topic.topic == "PostgreSQL"
    assert topic.hits == 3
    assert topic.promoted_at is not None
    vector_hits = runtime.repository.search_items_by_vector(
        scope,
        (1.0, 0.0),
        model_id="memory-embed",
        kinds=("fact", "interest"),
    )
    assert {item.id for item in vector_hits} == {item.id for item in rows}
    older_item = runtime.repository.save_item(
        scope,
        MemoryItem(
            id="",
            tenant_id=1,
            subject_id="alice",
            kind="fact",
            topic="legacy fact",
            content="Written before vector recall was configured",
            normalized_key="legacy-fact",
        ),
    )
    config = MemoryExtractionConfig(
        enabled=True,
        embedding_model_id="memory-embed",
    )
    assert runtime.embedding_store.backfill(scope, config, limit=1) == 1
    assert runtime.embedding_store.backfill(scope, config, limit=1) == 0
    backfilled_hits = runtime.repository.search_items_by_vector(
        scope,
        (1.0, 0.0),
        model_id="memory-embed",
        kinds=("fact",),
    )
    assert older_item.id in {item.id for item in backfilled_hits}
    engine.dispose()


def test_sql_runtime_wires_manual_create_and_update_effects():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    memory_metadata.create_all(engine)
    usage_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(tenants).values(
                id=1,
                memory_config={
                    "enabled": True,
                    "embedding_model_id": "memory-embed",
                    "max_items": 2,
                },
            )
        )

    runtime = register_sql_memory_extraction_runtime(
        _Executor(), sessions, _ModelService()
    )
    scope = MemoryScope(1, "alice")
    created = runtime.create_item(scope, "profile", "Uses Python", 0)
    assert created.importance == 3
    subject = runtime.repository.get_subject(scope)
    assert subject is not None and "Uses Python" in subject.block_text
    assert runtime.repository.item_embeddings(scope, [created.id], "memory-embed")

    updated = runtime.update_item(scope, created.id, "Uses Python 3.13", 5)
    assert updated.content == "Uses Python 3.13"
    assert runtime.repository.item_embeddings(scope, [created.id], "memory-embed")
    subject = runtime.repository.get_subject(scope)
    assert subject is not None and "Python 3.13" in subject.block_text

    settings = runtime.get_settings(scope)
    assert settings.workspace_enabled is True
    assert settings.user_enabled is True
    assert settings.item_count == 1
    topic = runtime.repository.bump_topic(scope, "RAG quality", "ragquality")
    assert topic is not None
    promoted = runtime.promote_topic(scope, topic.id)
    assert promoted.kind == "interest"
    assert promoted.origin == "manual"
    citation = MemoryDocAffinity("", 1, "alice", "doc-1", "kb-1", "Runbook")
    runtime.record_answer_sources(scope, [citation, citation])
    runtime.record_answer_sources(scope, [citation])
    documents, total = runtime.list_documents(scope, limit=10, offset=0)
    assert total == 1 and documents[0].title == "Runbook" and documents[0].hits == 2
    assert runtime.document_affinity(scope, ["doc-1"]) == {"doc-1": 2}
    retrieval_context = runtime.retrieval_context_for(scope)
    assert retrieval_context.background == "Uses Python 3.13"
    assert retrieval_context.interests == ("RAG quality",)
    assert retrieval_context.documents == ("Runbook",)
    runtime.delete_document(scope, documents[0].id)
    assert runtime.document_affinity(scope, ["doc-1"]) == {}
    disabled = runtime.set_enabled(scope, False)
    assert disabled.user_enabled is False
    assert disabled.effective is False
    assert runtime.clear_memories(scope) == 2
    subject = runtime.repository.get_subject(scope)
    assert subject is not None and subject.block_text == ""
    engine.dispose()
