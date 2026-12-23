from rag_agentic.application.conversation_history_indexing import ConversationHistoryIndexer
from rag_agentic.application.conversation_history_indexing import QueuedConversationPassageWriter
from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.knowledge_qa_finalization import KnowledgeQATurnFinalizer
from rag_agentic.application.conversation_history_runtime import (
    register_sql_conversation_history_runtime,
)
from rag_agentic.application.repository.conversation_history import (
    SQLConversationHistoryKnowledgeStore,
    SQLConversationHistorySettingsRepository,
    knowledge_bases,
    knowledges,
    metadata as history_metadata,
    tenants as history_tenants,
)
from rag_agentic.application.repository.message import (
    ConversationMessage,
    metadata as message_metadata,
)
from rag_agentic.application.conversation_vector_search import ConversationHistoryConfig
from rag_agentic.models.document_process import DocumentProcessPayload
from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker


class ConfigProvider:
    def __init__(self, config):
        self.config = config
        self.calls = []

    def get_chat_history_config(self, tenant_id):
        self.calls.append(tenant_id)
        return self.config

    def get_retrieval_config(self, _tenant_id):
        raise AssertionError("indexing does not load retrieval parameters")


class Messages:
    def __init__(self, linked=True):
        self.linked = linked
        self.calls = []

    def update_message_knowledge_id(self, message_id, knowledge_id):
        self.calls.append((message_id, knowledge_id))
        return self.linked


class PassageWriter:
    def __init__(self, knowledge_id="doc-1", error=None):
        self.knowledge_id = knowledge_id
        self.error = error
        self.calls = []

    def create_passage_knowledge(self, tenant_id, kb_id, embedding_model_id, passage):
        self.calls.append((tenant_id, kb_id, embedding_model_id, passage))
        if self.error:
            raise self.error
        return self.knowledge_id


def test_index_completed_turn_strips_thinking_creates_passage_and_links_message():
    config = ConversationHistoryConfig(True, "history-kb", "embedding-1")
    provider = ConfigProvider(config)
    messages = Messages()
    writer = PassageWriter()
    indexer = ConversationHistoryIndexer(messages, provider, writer)

    indexed = indexer.index_completed_turn(
        7,
        "What did we decide?",
        "<think>private reasoning</think>We chose Python.",
        "assistant-1",
        "session-1",
    )

    assert indexed
    assert provider.calls == [7]
    assert writer.calls == [
        (7, "history-kb", "embedding-1", "[Session: session-1]\nQ: What did we decide?\nA: We chose Python.")
    ]
    assert messages.calls == [("assistant-1", "doc-1")]


def test_index_completed_turn_skips_unconfigured_or_empty_turns():
    provider = ConfigProvider(ConversationHistoryConfig(enabled=True, knowledge_base_id="history-kb"))
    messages = Messages()
    writer = PassageWriter()
    indexer = ConversationHistoryIndexer(messages, provider, writer)

    assert not indexer.index_completed_turn(7, "question", "answer", "assistant-1", "session-1")
    assert not indexer.index_completed_turn(7, "  ", "<think>only reasoning</think>", "assistant-1", "session-1")
    assert not writer.calls
    assert not messages.calls


def test_index_completed_turn_is_best_effort_when_writer_or_message_link_fails():
    config = ConversationHistoryConfig(True, "history-kb", "embedding-1")
    writer_failure = ConversationHistoryIndexer(
        Messages(), ConfigProvider(config), PassageWriter(error=RuntimeError("queue unavailable"))
    )
    link_failure_messages = Messages(linked=False)
    link_failure = ConversationHistoryIndexer(
        link_failure_messages, ConfigProvider(config), PassageWriter()
    )

    assert not writer_failure.index_completed_turn(7, "q", "a", "assistant-1", "session-1")
    assert not link_failure.index_completed_turn(7, "q", "a", "assistant-1", "session-1")
    assert link_failure_messages.calls == [("assistant-1", "doc-1")]


def test_queued_passage_writer_persists_record_and_enqueues_shared_document_worker():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    history_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(knowledge_bases).values(
                id="history-kb", tenant_id=7, embedding_model_id="embedding-1", deleted_at=None
            )
        )

    class Enqueuer:
        def __init__(self):
            self.tasks = []

        def enqueue(self, task):
            self.tasks.append(task)

    enqueuer = Enqueuer()
    store = SQLConversationHistoryKnowledgeStore(sessions)
    writer = QueuedConversationPassageWriter(store, enqueuer)

    knowledge_id = writer.create_passage_knowledge(
        7, "history-kb", "embedding-1", " [Session: s]\nQ: q\nA: a "
    )

    with sessions() as session:
        row = session.execute(
            select(knowledges).where(knowledges.c.id == knowledge_id)
        ).mappings().one()
    payload = DocumentProcessPayload.from_json(enqueuer.tasks[0].payload)
    assert row["type"] == "passage"
    assert row["parse_status"] == "pending"
    assert row["enable_status"] == "disabled"
    assert payload.tenant_id == 7
    assert payload.knowledge_id == knowledge_id
    assert payload.knowledge_base_id == "history-kb"
    assert payload.passages == ("[Session: s]\nQ: q\nA: a",)
    assert enqueuer.tasks[0].type == "document:process"
    engine.dispose()


def test_queued_passage_writer_rejects_wrong_tenant_and_marks_enqueue_failure():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    history_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(knowledge_bases).values(
                id="history-kb", tenant_id=7, embedding_model_id="embedding-1", deleted_at=None
            )
        )
    store = SQLConversationHistoryKnowledgeStore(sessions)

    class FailedEnqueuer:
        def enqueue(self, _task):
            raise RuntimeError("queue offline")

    writer = QueuedConversationPassageWriter(store, FailedEnqueuer())
    try:
        writer.create_passage_knowledge(8, "history-kb", "embedding-1", "Q: q\nA: a")
    except LookupError:
        pass
    else:
        raise AssertionError("cross-tenant knowledge base should be rejected")

    knowledge_id = writer.create_passage_knowledge(
        7, "history-kb", "embedding-1", "Q: q\nA: a"
    )
    with sessions() as session:
        row = session.execute(
            select(knowledges).where(knowledges.c.id == knowledge_id)
        ).mappings().one()
    assert row["parse_status"] == "failed"
    engine.dispose()


def test_sql_history_settings_repository_reads_tenant_scoped_config():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    history_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(history_tenants).values(
                id=7,
                chat_history_config={
                    "enabled": True,
                    "knowledge_base_id": "history-kb",
                    "embedding_model_id": "embedding-1",
                },
                retrieval_config={"embedding_top_k": 32},
            )
        )
    repository = SQLConversationHistorySettingsRepository(sessions)

    history, retrieval = repository.get_conversation_history_settings(7)

    assert history["knowledge_base_id"] == "history-kb"
    assert retrieval["embedding_top_k"] == 32
    assert repository.get_conversation_history_settings(8) == ({}, {})
    engine.dispose()


def test_completed_chat_turn_indexes_and_links_history_document_end_to_end():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    message_metadata.create_all(engine)
    history_metadata.create_all(engine)
    sessions = sessionmaker(engine)
    with sessions.begin() as session:
        session.execute(
            insert(knowledge_bases).values(
                id="history-kb", tenant_id=7, embedding_model_id="embedding-1", deleted_at=None
            )
        )
        session.execute(
            insert(history_tenants).values(
                id=7,
                chat_history_config={
                    "enabled": True,
                    "knowledge_base_id": "history-kb",
                    "embedding_model_id": "embedding-1",
                },
                retrieval_config={"embedding_top_k": 20},
            )
        )

    class Enqueuer:
        def __init__(self):
            self.tasks = []

        def enqueue(self, task):
            self.tasks.append(task)

    enqueuer = Enqueuer()
    runtime = register_sql_conversation_history_runtime(sessions, enqueuer)
    messages = runtime.messages
    messages.create_message(
        ConversationMessage("assistant-1", "session-1", "assistant", "", request_id="r1")
    )
    finalizer = KnowledgeQATurnFinalizer(messages, conversation_history=runtime.indexer)
    chat = ChatManage(
        tenant_id=7,
        query="What did we decide?",
        session_id="session-1",
        message_id="assistant-1",
    )

    finalizer(
        chat,
        ChatCompletionStreamEvent(
            "answer-1",
            "final_answer",
            "session-1",
            content="<think>secret</think>We chose Python.",
            done=True,
        ),
    )

    stored = messages.get_message("session-1", "assistant-1")
    payload = DocumentProcessPayload.from_json(enqueuer.tasks[0].payload)
    assert stored is not None and stored.is_completed
    assert stored.knowledge_id == payload.knowledge_id
    assert "secret" not in payload.passages[0]
    assert "We chose Python." in payload.passages[0]
    engine.dispose()
