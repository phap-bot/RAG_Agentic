import json

from rag_agentic.application.knowledge_post_process_fanout import (
    enqueue_post_process_tasks,
)
from rag_agentic.application.knowledge_post_process_plan import (
    plan_knowledge_post_process,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.transport.knowledge_post_process_tasks import PostProcessTaskContext


class RecordingEnqueuer:
    def __init__(self, fail_types=()):
        self.fail_types = set(fail_types)
        self.tasks = []

    def enqueue(self, task):
        if task.type in self.fail_types:
            raise RuntimeError(f"queue rejected {task.type}")
        self.tasks.append(task)
        return object()


def _context():
    return PostProcessTaskContext(
        tenant_id=3,
        knowledge_base_id="kb-a",
        knowledge_id="doc-a",
        attempt=2,
    )


def _plan():
    chunks = [
        ChunkRecord(id=f"text-{n}", knowledge_id="doc-a", content=f"Useful text {n}")
        for n in range(21)
    ]
    return plan_knowledge_post_process(
        chunks,
        summary_enabled=True,
        question_generation_enabled=True,
        needs_embedding_model=True,
        graph_enabled=True,
        wiki_auto_generate_enabled=True,
        auto_tag_enabled=True,
    )


def test_fanout_schedules_each_task_family_and_preserves_owned_slots():
    enqueuer = RecordingEnqueuer()
    result = enqueue_post_process_tasks(
        _plan(),
        _context(),
        enqueuer=enqueuer,
        summary_model_id="summary-model",
        wiki_slot_owned=True,
    )
    assert result.summary_enqueued
    assert result.question_batches_enqueued == 2
    assert result.graph_tasks_enqueued == 21
    assert result.wiki_trigger_enqueued
    assert result.wiki_slot_owned
    assert result.auto_tag_enqueued
    assert result.wiki_enqueue_error is None
    assert result.unowned_slots == 0
    assert [task.type for task in enqueuer.tasks] == (
        ["knowledge:auto_tag", "summary:generation"]
        + ["question:generation"] * 2
        + ["chunk:extract"] * 21
        + ["wiki:ingest"]
    )
    first_graph = json.loads(enqueuer.tasks[4].payload)
    assert first_graph["chunk_id"] == "text-0"
    assert first_graph["model_id"] == "summary-model"


def test_partial_fanout_returns_exact_missing_slot_count():
    enqueuer = RecordingEnqueuer(fail_types={"summary:generation", "chunk:extract"})
    result = enqueue_post_process_tasks(
        _plan(),
        _context(),
        enqueuer=enqueuer,
        summary_model_id="m",
        wiki_slot_owned=True,
    )
    assert not result.summary_enqueued
    assert result.question_batches_enqueued == 2
    assert result.graph_tasks_enqueued == 0
    assert result.unowned_slots == 22  # summary + 21 graph workers


def test_wiki_trigger_failure_keeps_durable_slot_owned_for_retry():
    enqueuer = RecordingEnqueuer(fail_types={"wiki:ingest"})
    result = enqueue_post_process_tasks(
        _plan(),
        _context(),
        enqueuer=enqueuer,
        summary_model_id="m",
        wiki_slot_owned=True,
    )
    assert not result.wiki_trigger_enqueued
    assert isinstance(result.wiki_enqueue_error, RuntimeError)
    assert result.wiki_slot_owned
    assert result.unowned_slots == 0


def test_missing_enqueuer_releases_every_counted_task_slot():
    result = enqueue_post_process_tasks(
        _plan(),
        _context(),
        enqueuer=None,
        summary_model_id="m",
        wiki_slot_owned=False,
    )
    assert not result.summary_enqueued
    assert result.question_batches_enqueued == 0
    assert result.graph_tasks_enqueued == 0
    assert not result.auto_tag_enqueued
    assert result.unowned_slots == 25  # summary + 2 question + 21 graph + wiki


def test_failed_best_effort_autotag_does_not_hold_parse_finalization():
    enqueuer = RecordingEnqueuer(fail_types={"knowledge:auto_tag"})
    result = enqueue_post_process_tasks(
        _plan(),
        _context(),
        enqueuer=enqueuer,
        summary_model_id="m",
        wiki_slot_owned=True,
    )
    assert not result.auto_tag_enqueued
    assert result.unowned_slots == 0
