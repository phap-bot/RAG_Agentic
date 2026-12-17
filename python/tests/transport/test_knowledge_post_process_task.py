import json
from threading import Event

from sqlalchemy import create_engine, insert, select
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessDependencies,
    KnowledgePostProcessPolicy,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_post_process_runtime import (
    register_sql_knowledge_post_process_runtime,
)
from rag_agentic.application.repository import knowledge_post_process as schema
from rag_agentic.transport.knowledge_post_process_task import (
    KnowledgePostProcessTaskDependencies,
    knowledge_post_process_task,
    register_knowledge_post_process_task,
)
from rag_agentic.transport.sync_task import SyncTaskExecutor, TaskOptions


class Repository:
    def __init__(self):
        self.events = []

    def get_knowledge_by_id_only(self, knowledge_id):
        return {
            "id": knowledge_id,
            "tenant_id": 4,
            "knowledge_base_id": "kb-2",
            "parse_status": "processing",
        }

    def get_knowledge_base_by_id_only(self, knowledge_base_id):
        return {
            "id": knowledge_base_id,
            "tenant_id": 4,
            "summary_model_id": "model-1",
        }

    def list_chunks_by_knowledge_id_and_types(self, tenant_id, knowledge_id, types):
        return [
            ChunkRecord(
                id="chunk-1",
                knowledge_id=knowledge_id,
                content="Useful content",
                knowledge_base_id="kb-2",
                tenant_id=tenant_id,
            )
        ]

    def complete_processing_without_subtasks(self, tenant_id, knowledge_id):
        raise AssertionError("document has summary work")

    def set_finalizing(self, tenant_id, knowledge_id, expected_subtasks):
        self.events.append(("finalizing", tenant_id, knowledge_id, expected_subtasks))
        return True

    def seed_finalizing_with_wiki_op(
        self, tenant_id, knowledge_id, knowledge_base_id, expected_subtasks, pending_op
    ):
        raise AssertionError("wiki is disabled")

    def release_subtask_slot(self, tenant_id, knowledge_id, attempt):
        raise AssertionError("summary task should enqueue")

    def update_summary_status(self, tenant_id, knowledge_id, status):
        self.events.append(("summary_status", status))


def test_registered_handler_runs_application_and_enqueues_child_task():
    executor = SyncTaskExecutor(sleeper=lambda _delay: None)
    repository = Repository()
    child_finished = Event()
    seen_child_payloads = []

    def handle_summary(_context, task):
        seen_child_payloads.append(json.loads(task.payload))
        child_finished.set()

    executor.register_handler("summary:generation", handle_summary)
    dependencies = KnowledgePostProcessDependencies(
        repository=repository,
        task_enqueuer=None,
        resolve_policy=lambda _knowledge, _kb: KnowledgePostProcessPolicy(
            summary_enabled=True,
            question_generation_enabled=False,
            needs_embedding_model=False,
            graph_enabled=False,
            wiki_auto_generate_enabled=False,
            wiki_indexing_enabled=False,
            auto_tag_enabled=False,
        ),
    )
    register_knowledge_post_process_task(
        executor, KnowledgePostProcessTaskDependencies(dependencies)
    )
    payload = json.dumps(
        {
            "tenant_id": 4,
            "knowledge_id": "doc-4",
            "knowledge_base_id": "kb-2",
            "attempt": 7,
        }
    ).encode()
    executor.enqueue(
        knowledge_post_process_task(payload), TaskOptions(max_retry=0)
    )

    assert child_finished.wait(2)
    assert repository.events == [
        ("finalizing", 4, "doc-4", 1),
        ("summary_status", "pending"),
    ]
    assert seen_child_payloads == [
        {
            "tenant_id": 4,
            "knowledge_base_id": "kb-2",
            "knowledge_id": "doc-4",
            "attempt": 7,
        }
    ]


def test_post_process_task_uses_same_lite_queue_contract_as_image_tasks():
    task = knowledge_post_process_task(b"{}")
    assert task.type == "knowledge:post_process"
    assert task.options.queue == "postprocess"
    assert task.options.max_retry == 3
    assert task.options.timeout_seconds == 1800


def test_sql_runtime_composes_policy_repository_and_registered_task_handler():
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
                id="doc-rt",
                tenant_id=4,
                knowledge_base_id="kb-rt",
                parse_status="processing",
                pending_subtasks_count=0,
                summary_status="none",
                metadata=None,
                error_message="",
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._knowledge_bases).values(
                id="kb-rt",
                tenant_id=4,
                type="document",
                summary_model_id="model-rt",
                indexing_strategy={
                    "vector_enabled": False,
                    "keyword_enabled": False,
                    "wiki_enabled": False,
                    "graph_enabled": False,
                },
                question_generation_config={"enabled": False},
                extract_config={"enabled": False},
                wiki_config={},
                auto_tag_config={"enabled": False},
                deleted_at=None,
            )
        )
        session.execute(
            insert(schema._chunks).values(
                id="chunk-rt",
                tenant_id=4,
                knowledge_id="doc-rt",
                knowledge_base_id="kb-rt",
                content="Runtime summary input",
                chunk_index=0,
                chunk_type="text",
                is_enabled=True,
                deleted_at=None,
            )
        )

    executor = SyncTaskExecutor(sleeper=lambda _delay: None)
    summary_finished = Event()
    seen_summary_payloads = []

    def handle_summary(_context, task):
        seen_summary_payloads.append(json.loads(task.payload))
        summary_finished.set()

    executor.register_handler("summary:generation", handle_summary)
    repository = register_sql_knowledge_post_process_runtime(executor, sessions)
    payload = json.dumps(
        {
            "tenant_id": 4,
            "knowledge_id": "doc-rt",
            "knowledge_base_id": "kb-rt",
            "attempt": 2,
            "language": "vi-VN",
        }
    ).encode()
    executor.enqueue(
        knowledge_post_process_task(payload), TaskOptions(max_retry=0)
    )

    assert summary_finished.wait(2)
    assert seen_summary_payloads == [
        {
            "tenant_id": 4,
            "knowledge_base_id": "kb-rt",
            "knowledge_id": "doc-rt",
            "language": "vi-VN",
            "attempt": 2,
        }
    ]
    with sessions() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "finalizing"
    assert row["pending_subtasks_count"] == 1
    assert row["summary_status"] == "pending"
    assert repository.latest_attempt("doc-rt") == 0
