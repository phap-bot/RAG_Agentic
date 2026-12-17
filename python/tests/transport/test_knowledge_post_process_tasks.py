import json

from rag_agentic.application.knowledge_post_process_plan import QuestionGenerationBatch
from rag_agentic.transport.knowledge_post_process_tasks import (
    PostProcessTaskContext,
    chunk_extract_task,
    knowledge_auto_tag_task,
    question_generation_tasks,
    summary_generation_task,
    wiki_ingest_trigger_task,
)


def _context(**overrides):
    values = {
        "tenant_id": 9,
        "knowledge_base_id": "kb-1",
        "knowledge_id": "doc-1",
        "language": "vi-VN",
        "attempt": 4,
        "tracing": {"lf_traceparent": "00-trace-span-01", "ignored": "x"},
    }
    values.update(overrides)
    return PostProcessTaskContext(**values)


def _payload(task):
    return json.loads(task.payload)


def test_summary_task_matches_go_payload_and_queue_contract():
    task = summary_generation_task(_context())
    assert task.type == "summary:generation"
    assert task.options.queue == "summary"
    assert task.options.max_retry == 3
    assert task.options.timeout_seconds == 1800
    assert _payload(task) == {
        "lf_traceparent": "00-trace-span-01",
        "tenant_id": 9,
        "knowledge_base_id": "kb-1",
        "knowledge_id": "doc-1",
        "language": "vi-VN",
        "attempt": 4,
    }


def test_auto_tag_task_uses_short_retry_budget_and_summary_queue():
    task = knowledge_auto_tag_task(_context())
    assert task.type == "knowledge:auto_tag"
    assert task.options.queue == "summary"
    assert task.options.max_retry == 2
    assert task.options.timeout_seconds == 120


def test_question_tasks_carry_chunk_ids_and_batch_context_only():
    tasks = question_generation_tasks(
        _context(),
        (
            QuestionGenerationBatch(0, ("c1", "c2"), question_count=3),
            QuestionGenerationBatch(
                1, ("c3",), previous_chunk_id="c2", question_count=10
            ),
        ),
    )
    assert len(tasks) == 2
    assert [_payload(task) for task in tasks] == [
        {
            "lf_traceparent": "00-trace-span-01",
            "tenant_id": 9,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "language": "vi-VN",
            "attempt": 4,
            "question_count": 3,
            "chunk_ids": ["c1", "c2"],
        },
        {
            "lf_traceparent": "00-trace-span-01",
            "tenant_id": 9,
            "knowledge_base_id": "kb-1",
            "knowledge_id": "doc-1",
            "language": "vi-VN",
            "attempt": 4,
            "question_count": 10,
            "chunk_ids": ["c3"],
            "batch_index": 1,
            "prev_chunk_id": "c2",
        },
    ]
    assert all(task.type == "question:generation" for task in tasks)
    assert all(task.options.queue == "question" for task in tasks)
    assert all(task.options.max_retry == 3 for task in tasks)
    assert all(task.options.timeout_seconds == 1800 for task in tasks)


def test_graph_task_preserves_attempt_and_chunk_ordinal():
    task = chunk_extract_task(
        _context(), chunk_id="chunk-4", model_id="model-2", chunk_index=0
    )
    assert task.type == "chunk:extract"
    assert task.options.queue == "graph"
    assert _payload(task) == {
        "lf_traceparent": "00-trace-span-01",
        "tenant_id": 9,
        "chunk_id": "chunk-4",
        "model_id": "model-2",
        "knowledge_id": "doc-1",
        "attempt": 4,
    }


def test_wiki_trigger_is_delayed_and_does_not_include_per_document_fields():
    task = wiki_ingest_trigger_task(_context())
    assert task.type == "wiki:ingest"
    assert task.options.queue == "wiki"
    assert task.options.max_retry == 10
    assert task.options.timeout_seconds == 3600
    assert task.options.process_in_seconds == 30
    assert _payload(task) == {
        "lf_traceparent": "00-trace-span-01",
        "tenant_id": 9,
        "knowledge_base_id": "kb-1",
        "language": "vi-VN",
    }


def test_zero_optional_fields_are_omitted_like_go_json_tags():
    context = _context(attempt=0, language="", tracing=None)
    summary = _payload(summary_generation_task(context))
    graph = _payload(
        chunk_extract_task(context, chunk_id="c1", model_id="", chunk_index=0)
    )
    assert "attempt" not in summary
    assert "language" not in summary
    assert "lf_traceparent" not in summary
    assert graph == {
        "tenant_id": 9,
        "chunk_id": "c1",
        "model_id": "",
        "knowledge_id": "doc-1",
    }
