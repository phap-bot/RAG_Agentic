from threading import Event
import json

from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from rag_agentic.application.knowledge_post_process_runtime import (
    register_sql_knowledge_post_process_runtime,
)
from rag_agentic.application.knowledge_graph_extraction import (
    GraphExtractionPromptConfig,
)
from rag_agentic.application.knowledge_question_generation import (
    QuestionGenerationConfig,
)
from rag_agentic.application.repository import knowledge_post_process as schema
from rag_agentic.models.api import ChatResponse
from rag_agentic.transport.knowledge_post_process_tasks import TYPE_QUESTION_GENERATION
from rag_agentic.transport.knowledge_post_process_tasks import TYPE_CHUNK_EXTRACT
from rag_agentic.transport.sync_task import SyncTaskExecutor, Task, TaskOptions


class ChatModel:
    def chat(self, _messages, _options):
        return ChatResponse(content="How does the stored document work?")


class ModelService:
    def get_chat_model(self, _tenant_id, _model_id):
        return ChatModel()


class EmbeddingService:
    def get_embedding_model_for_tenant(self, _tenant_id, _model_id):
        return object()


class Index:
    def __init__(self, indexed):
        self.indexed = indexed

    def batch_index(self, _model, rows, retrievers):
        self.indexed.append((list(rows), tuple(retrievers)))


def test_sql_post_process_runtime_registers_and_runs_question_generation():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    schema._metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.execute(
            insert(schema._knowledges).values(
                id="doc-q-runtime",
                tenant_id=17,
                knowledge_base_id="kb-q-runtime",
                parse_status="finalizing",
                title="Runtime guide",
                metadata={},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-q-runtime",
                tenant_id=17,
                type="document",
                summary_model_id="chat-q-runtime",
                embedding_model_id="embed-q-runtime",
                indexing_strategy={"vector_enabled": True, "keyword_enabled": False},
                question_generation_config={
                    "enabled": True,
                    "model_id": "chat-q-runtime",
                },
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._chunks).values(
                id="chunk-q-runtime",
                tenant_id=17,
                knowledge_id="doc-q-runtime",
                knowledge_base_id="kb-q-runtime",
                content="The Python worker runs a batched, revision-checked question-generation pipeline.",
                content_revision=4,
                chunk_index=0,
                is_enabled=True,
                start_at=0,
                end_at=80,
                chunk_type="text",
                image_info="[]",
                deleted_at=None,
            )
        )

    executor = SyncTaskExecutor(sleeper=lambda _delay: None)
    indexed = []
    register_sql_knowledge_post_process_runtime(
        executor,
        sessions,
        question_model_service=ModelService(),
        question_embedding_model_service=EmbeddingService(),
        question_index_resolver=lambda _kb: Index(indexed),
        question_generation_config=QuestionGenerationConfig(
            "Generate questions for {{content}}"
        ),
    )
    task = Task(
        TYPE_QUESTION_GENERATION,
        json.dumps(
            {
                "tenant_id": 17,
                "knowledge_base_id": "kb-q-runtime",
                "knowledge_id": "doc-q-runtime",
                "attempt": 0,
                "chunk_ids": ["chunk-q-runtime"],
                "question_count": 1,
            }
        ).encode(),
        TaskOptions(max_retry=0, timeout_seconds=5),
    )

    executor.enqueue(task)
    deadline = Event()
    # The sync executor intentionally owns a daemon thread. Poll the SQL state
    # through the public schema until the task's metadata CAS has completed.
    import time

    end = time.monotonic() + 3
    stored = None
    while time.monotonic() < end:
        with sessions() as session:
            stored = session.execute(
                select(schema._chunks.c.metadata).where(
                    schema._chunks.c.id == "chunk-q-runtime"
                )
            ).scalar_one()
        if stored and indexed:
            break
        deadline.wait(0.01)

    assert stored["generated_questions"][0]["question"] == "How does the stored document work?"
    assert stored["generated_questions_revision"] == 4
    assert len(indexed) == 1
    assert indexed[0][0][0]["content"] == "Runtime guide\nHow does the stored document work?"
    assert indexed[0][1] == ("vector",)


def test_sql_post_process_runtime_registers_and_runs_graph_extraction():
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    schema._metadata.create_all(engine)
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as session:
        session.execute(
            insert(schema._knowledges).values(
                id="doc-graph-runtime",
                tenant_id=17,
                knowledge_base_id="kb-graph-runtime",
                parse_status="finalizing",
                metadata={},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-graph-runtime",
                tenant_id=17,
                summary_model_id="chat-graph-runtime",
                indexing_strategy={"graph_enabled": True},
                extract_config={"enabled": True, "tags": ["owns"]},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._chunks).values(
                id="chunk-graph-runtime",
                tenant_id=17,
                knowledge_id="doc-graph-runtime",
                knowledge_base_id="kb-graph-runtime",
                content="Alice owns Acme.",
                chunk_index=0,
                is_enabled=True,
                chunk_type="text",
                deleted_at=None,
            )
        )

    class GraphModel:
        def chat(self, _messages, _options):
            return ChatResponse(
                content='[{"entity":"Alice"},{"entity1":"Alice",'
                '"entity2":"Acme","relation":"owns"}]',
                finish_reason="stop",
            )

    class GraphModelService:
        def get_chat_model(self, _tenant_id, _model_id):
            return GraphModel()

    class GraphWriter:
        def __init__(self):
            self.done = Event()
            self.calls = []

        def add_graph(self, kb_id, knowledge_id, graph):
            self.calls.append((kb_id, knowledge_id, graph))
            self.done.set()

    writer = GraphWriter()
    executor = SyncTaskExecutor(sleeper=lambda _delay: None)
    register_sql_knowledge_post_process_runtime(
        executor,
        sessions,
        graph_model_service=GraphModelService(),
        graph_writer=writer,
        graph_extraction_prompt=GraphExtractionPromptConfig("Extract graph: %s"),
    )

    executor.enqueue(
        Task(
            TYPE_CHUNK_EXTRACT,
            json.dumps(
                {
                    "tenant_id": 17,
                    "knowledge_id": "doc-graph-runtime",
                    "knowledge_base_id": "kb-graph-runtime",
                    "chunk_id": "chunk-graph-runtime",
                    "model_id": "chat-graph-runtime",
                }
            ).encode(),
            TaskOptions(max_retry=0, timeout_seconds=5),
        )
    )

    assert writer.done.wait(5)
    assert writer.calls[0][:2] == ("kb-graph-runtime", "doc-graph-runtime")
    assert writer.calls[0][2]["node"][0]["chunks"] == ["chunk-graph-runtime"]
