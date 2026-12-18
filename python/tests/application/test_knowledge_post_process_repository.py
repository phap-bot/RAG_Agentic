import json

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.exc import StatementError
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.knowledge_post_process_config import (
    resolve_knowledge_post_process_policy,
)
from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessDependencies,
    handle_knowledge_post_process_task,
)
from rag_agentic.application.repository import knowledge_post_process as schema
from rag_agentic.application.repository.knowledge_post_process import (
    SQLKnowledgePostProcessRepository,
)


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    schema._metadata.create_all(engine)
    return engine, SQLKnowledgePostProcessRepository(sessionmaker(bind=engine))


def _knowledge(**values):
    row = {
        "id": "doc-1",
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "parse_status": "processing",
        "pending_subtasks_count": 0,
        "summary_status": "none",
        "metadata": {"process_overrides": {"summary_enabled": False}},
        "error_message": "old failure",
        "processed_at": None,
        "updated_at": None,
        "deleted_at": None,
    }
    return row | values


def _kb(**values):
    row = {
        "id": "kb-1",
        "tenant_id": 7,
        "type": "document",
        "summary_model_id": "summary-1",
        "indexing_strategy": {"vector_enabled": True},
        "question_generation_config": {"enabled": True, "question_count": 4},
        "extract_config": {"enabled": True},
        "wiki_config": {},
        "auto_tag_config": {"enabled": False},
        "deleted_at": None,
    }
    return row | values


def _insert(session, table, *rows):
    session.execute(insert(table), list(rows))


def test_read_methods_are_tenant_aware_and_map_chunk_types():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())
        _insert(session, schema._knowledge_bases, _kb())
        for chunk in (
            {
                "id": "chunk-2",
                "tenant_id": 7,
                "knowledge_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "content": "caption",
                "chunk_index": 2,
                "chunk_type": "image_caption",
                "is_enabled": True,
            },
            {
                "id": "chunk-1",
                "tenant_id": 7,
                "knowledge_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "content": "OCR text",
                "chunk_index": 1,
                "chunk_type": "image_ocr",
                "parent_chunk_id": "parent",
                "is_enabled": True,
            },
            {
                "id": "other-tenant",
                "tenant_id": 8,
                "knowledge_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "content": "must not leak",
                "chunk_index": 0,
                "chunk_type": "text",
                "is_enabled": True,
            },
        ):
            session.execute(insert(schema._chunks).values(**chunk))

    knowledge = repo.get_knowledge_by_id_only("doc-1")
    kb = repo.get_knowledge_base_by_id_only("kb-1")
    chunks = repo.list_chunks_by_knowledge_id_and_types(
        7, "doc-1", ("text", "image_ocr", "image_caption")
    )
    assert knowledge["metadata"] == {"process_overrides": {"summary_enabled": False}}
    assert kb["summary_model_id"] == "summary-1"
    assert [chunk.id for chunk in chunks] == ["chunk-1", "chunk-2"]
    assert chunks[0].tenant_id == 7
    assert chunks[0].parent_chunk_id == "parent"
    assert [
        chunk.id
        for chunk in repo.list_chunks_by_knowledge_id_and_types(
            8, "doc-1", ("text",)
        )
    ] == ["other-tenant"]


def test_graph_reads_scope_chunk_and_include_extraction_config():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())
        _insert(session, schema._knowledge_bases, _kb(extract_config={"enabled": True}))
        _insert(
            session,
            schema._chunks,
            {
                "id": "graph-chunk",
                "tenant_id": 7,
                "knowledge_id": "doc-1",
                "knowledge_base_id": "kb-1",
                "content": "Alice works at Acme.",
                "chunk_type": "text",
            },
        )

    assert repo.get_graph_knowledge(7, "doc-1")["parse_status"] == "processing"
    assert repo.get_graph_knowledge_base(7, "kb-1")["extract_config"] == {
        "enabled": True
    }
    assert repo.get_graph_chunk(7, "doc-1", "kb-1", "graph-chunk")["content"] == (
        "Alice works at Acme."
    )
    assert repo.get_graph_chunk(8, "doc-1", "kb-1", "graph-chunk") is None
    assert repo.get_graph_chunk(7, "missing-doc", "kb-1", "graph-chunk") is None


def test_question_repository_reads_scoped_text_and_enabled_image_evidence_and_cas_writes():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge(title="Migration", metadata={}))
        _insert(
            session,
            schema._knowledge_bases,
            _kb(embedding_model_id="embed-1"),
        )
        session.execute(
            insert(schema._chunks).values(
                id="text-1",
                tenant_id=7,
                knowledge_id="doc-1",
                knowledge_base_id="kb-1",
                content="Current body",
                content_revision=2,
                chunk_index=0,
                is_enabled=True,
                chunk_type="text",
                metadata={"old": "value"},
                deleted_at=None,
            )
        )
        for chunk_id, child_type, enabled, caption, ocr in (
            ("caption", "image_caption", True, "A diagram", ""),
            ("ocr", "image_ocr", True, "", "Scanned words"),
            ("disabled", "image_ocr", False, "", "removed text"),
        ):
            session.execute(
                insert(schema._chunks).values(
                    id=chunk_id,
                    tenant_id=7,
                    knowledge_id="doc-1",
                    knowledge_base_id="kb-1",
                    content=caption or ocr,
                    chunk_index=1,
                    is_enabled=enabled,
                    chunk_type=child_type,
                    parent_chunk_id="text-1",
                    image_info=json.dumps(
                        [{"url": "image://1", "caption": caption, "ocr_text": ocr}]
                    ),
                    deleted_at=None,
                )
            )

    knowledge = repo.get_question_knowledge(7, "doc-1")
    kb = repo.get_question_knowledge_base(7, "kb-1")
    chunks = repo.get_question_chunks(7, "doc-1", "kb-1", ["text-1"])
    images = repo.get_question_image_info(7, "doc-1", "kb-1", ["text-1"])

    assert knowledge["title"] == "Migration"
    assert kb["embedding_model_id"] == "embed-1"
    assert [chunk.id for chunk in chunks] == ["text-1"]
    assert chunks[0].content_revision == 2
    merged_image = json.loads(images["text-1"])
    assert merged_image == [
        {"url": "image://1", "caption": "A diagram", "ocr_text": "Scanned words"}
    ]
    metadata = {
        "generated_questions": [
            {"id": "q-1", "question": "What is current?", "content_revision": 2}
        ],
        "generated_questions_revision": 2,
    }
    assert repo.update_generated_questions(7, "doc-1", "text-1", 2, metadata)
    assert not repo.update_generated_questions(7, "doc-1", "text-1", 1, metadata)
    with sessionmaker(bind=engine)() as session:
        stored = session.execute(
            select(schema._chunks.c.metadata).where(schema._chunks.c.id == "text-1")
        ).scalar_one()
    assert stored == metadata


def test_set_finalizing_is_a_tenant_scoped_compare_and_swap():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())

    assert repo.set_finalizing(7, "doc-1", 2)
    assert not repo.set_finalizing(7, "doc-1", 1)
    assert not repo.set_finalizing(8, "doc-1", 1)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "finalizing"
    assert row["pending_subtasks_count"] == 2
    assert row["error_message"] == ""


def test_empty_completion_clears_error_and_summary_state_atomically():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge(summary_status="failed"))

    assert repo.complete_processing_without_subtasks(7, "doc-1")
    assert not repo.complete_processing_without_subtasks(7, "doc-1")
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "completed"
    assert row["pending_subtasks_count"] == 0
    assert row["summary_status"] == "none"
    assert row["error_message"] == ""
    assert row["processed_at"] is not None


def test_finalize_decrements_and_promotes_only_when_counter_reaches_zero():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(
            session,
            schema._knowledges,
            _knowledge(parse_status="finalizing", pending_subtasks_count=2),
        )
        _insert(
            session,
            schema._processing_spans,
            {"id": 4, "knowledge_id": "doc-1", "attempt": 4},
        )

    repo.release_subtask_slot(7, "doc-1", 4)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "finalizing"
    assert row["pending_subtasks_count"] == 1

    repo.release_subtask_slot(7, "doc-1", 4)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "completed"
    assert row["pending_subtasks_count"] == 0
    assert row["error_message"] == ""
    assert row["processed_at"] is not None


def test_finalize_fences_old_attempt_and_clamps_duplicate_release_at_zero():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(
            session,
            schema._knowledges,
            _knowledge(parse_status="finalizing", pending_subtasks_count=1),
        )
        _insert(
            session,
            schema._processing_spans,
            {"id": 5, "knowledge_id": "doc-1", "attempt": 5},
        )

    repo.release_subtask_slot(7, "doc-1", 4)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["pending_subtasks_count"] == 1
    assert row["parse_status"] == "finalizing"

    repo.release_subtask_slot(7, "doc-1", 5)
    repo.release_subtask_slot(7, "doc-1", 5)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["pending_subtasks_count"] == 0
    assert row["parse_status"] == "completed"


def test_wiki_handoff_commits_finalizing_counter_and_pending_op_together():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())
        _insert(session, schema._knowledge_bases, _kb())

    promoted = repo.seed_finalizing_with_wiki_op(
        7,
        "doc-1",
        "kb-1",
        2,
        {"op": "ingest", "knowledge_id": "doc-1", "attempt": 3},
    )
    assert promoted
    with sessionmaker(bind=engine)() as session:
        knowledge = session.execute(select(schema._knowledges)).mappings().one()
        pending = session.execute(select(schema._pending_ops)).mappings().one()
    assert knowledge["parse_status"] == "finalizing"
    assert knowledge["pending_subtasks_count"] == 2
    assert pending["tenant_id"] == 7
    assert pending["task_type"] == "wiki:ingest"
    assert pending["scope"] == "knowledge_base"
    assert pending["scope_id"] == "kb-1"
    assert pending["dedup_key"] == "doc-1"
    assert pending["payload"]["attempt"] == 3


def test_wiki_pending_insert_failure_rolls_back_finalizing_transition():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())
        _insert(session, schema._knowledge_bases, _kb())

    with pytest.raises(StatementError):
        repo.seed_finalizing_with_wiki_op(
            7, "doc-1", "kb-1", 1, {"not_json": object()}
        )
    with sessionmaker(bind=engine)() as session:
        knowledge = session.execute(select(schema._knowledges)).mappings().one()
        pending_ops = session.execute(select(schema._pending_ops)).all()
    assert knowledge["parse_status"] == "processing"
    assert knowledge["pending_subtasks_count"] == 0
    assert pending_ops == []


def test_wiki_handoff_skips_state_change_if_kb_or_knowledge_scope_changed():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge())
        _insert(session, schema._knowledge_bases, _kb())

    assert not repo.seed_finalizing_with_wiki_op(
        8, "doc-1", "kb-1", 1, {"op": "ingest"}
    )
    assert not repo.seed_finalizing_with_wiki_op(
        7, "doc-1", "kb-other", 1, {"op": "ingest"}
    )
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
        pending_ops = session.execute(select(schema._pending_ops)).all()
    assert row["parse_status"] == "processing"
    assert pending_ops == []


def test_sql_repository_runs_postprocess_handler_through_summary_completion():
    engine, repo = _repository()
    with sessionmaker(bind=engine).begin() as session:
        _insert(session, schema._knowledges, _knowledge(metadata=None))
        _insert(
            session,
            schema._knowledge_bases,
            _kb(
                indexing_strategy={
                    "vector_enabled": False,
                    "keyword_enabled": False,
                    "wiki_enabled": False,
                    "graph_enabled": False,
                },
                question_generation_config={"enabled": False, "question_count": 0},
            ),
        )
        session.execute(
            insert(schema._chunks).values(
                id="chunk-1",
                tenant_id=7,
                knowledge_id="doc-1",
                knowledge_base_id="kb-1",
                content="Text for the summary model",
                chunk_index=0,
                chunk_type="text",
                is_enabled=True,
            )
        )

    class Enqueuer:
        tasks = []

        def enqueue(self, task):
            self.tasks.append(task)
            return object()

    enqueuer = Enqueuer()
    dependencies = KnowledgePostProcessDependencies(
        repository=repo,
        task_enqueuer=enqueuer,
        resolve_policy=resolve_knowledge_post_process_policy,
    )
    result = handle_knowledge_post_process_task(
        b'{"tenant_id":7,"knowledge_id":"doc-1","knowledge_base_id":"kb-1"}',
        dependencies,
    )
    assert result.fanout is not None and result.fanout.summary_enqueued
    assert [task.type for task in enqueuer.tasks] == ["summary:generation"]
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "finalizing"
    assert row["pending_subtasks_count"] == 1
    assert row["summary_status"] == "pending"

    repo.release_subtask_slot(7, "doc-1", 0)
    with sessionmaker(bind=engine)() as session:
        row = session.execute(select(schema._knowledges)).mappings().one()
    assert row["parse_status"] == "completed"
    assert row["pending_subtasks_count"] == 0
