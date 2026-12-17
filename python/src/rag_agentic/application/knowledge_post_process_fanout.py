"""Enqueue the planned post-process tasks and report slot ownership.

State transition and durable wiki-op seeding happen before this function.
Each queued task is attempted independently so a single enqueue failure does
not prevent unrelated enrichment work from starting; the caller releases the
reported unowned slots after fan-out.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Protocol

from rag_agentic.application.knowledge_post_process_plan import (
    KnowledgePostProcessPlan,
)
from rag_agentic.application.knowledge_post_process_state import (
    count_unowned_subtask_slots,
)
from rag_agentic.transport.knowledge_post_process_tasks import (
    PostProcessTaskContext,
    chunk_extract_task,
    knowledge_auto_tag_task,
    question_generation_tasks,
    summary_generation_task,
    wiki_ingest_trigger_task,
)
from rag_agentic.transport.sync_task import Task, TaskInfo

logger = logging.getLogger(__name__)


class TaskEnqueuer(Protocol):
    def enqueue(self, task: Task) -> TaskInfo: ...


@dataclass(frozen=True, slots=True)
class PostProcessFanoutResult:
    summary_enqueued: bool
    question_batches_enqueued: int
    graph_tasks_enqueued: int
    wiki_trigger_enqueued: bool
    wiki_slot_owned: bool
    auto_tag_enqueued: bool
    wiki_enqueue_error: Exception | None
    unowned_slots: int


def enqueue_post_process_tasks(
    plan: KnowledgePostProcessPlan,
    context: PostProcessTaskContext,
    *,
    enqueuer: TaskEnqueuer | None,
    summary_model_id: str,
    wiki_slot_owned: bool,
) -> PostProcessFanoutResult:
    """Fan out tasks in Go handler order and reconcile unowned counter slots.

    The durable wiki slot belongs to the atomically persisted per-knowledge
    wiki operation, not to successful enqueue of the debounced KB trigger.
    ``wiki_slot_owned`` must therefore come from the repository handoff result.
    """
    auto_tag_enqueued = False
    if plan.will_spawn_auto_tag:
        auto_tag_enqueued = _try_enqueue(
            enqueuer,
            knowledge_auto_tag_task(context),
            label="automatic tagging",
        )

    summary_enqueued = False
    if plan.will_spawn_summary:
        summary_enqueued = _try_enqueue(
            enqueuer, summary_generation_task(context), label="summary generation"
        )

    question_tasks = question_generation_tasks(context, plan.question_batches)
    question_enqueued = sum(
        _try_enqueue(enqueuer, task, label=f"question batch {index}")
        for index, task in enumerate(question_tasks)
    )

    graph_enqueued = 0
    for index, chunk in enumerate(plan.graph_chunks):
        task = chunk_extract_task(
            context,
            chunk_id=chunk.id,
            model_id=summary_model_id,
            chunk_index=index,
        )
        graph_enqueued += _try_enqueue(
            enqueuer, task, label=f"graph chunk {chunk.id}"
        )

    wiki_trigger_enqueued = False
    wiki_enqueue_error: Exception | None = None
    if plan.will_spawn_wiki:
        try:
            if enqueuer is None:
                raise RuntimeError("task enqueuer is unavailable")
            enqueuer.enqueue(wiki_ingest_trigger_task(context))
            wiki_trigger_enqueued = True
        except Exception as error:
            wiki_enqueue_error = error
            logger.warning("Failed to enqueue wiki ingest trigger: %s", error)

    unowned_slots = count_unowned_subtask_slots(
        question_batches=len(plan.question_batches),
        graph_chunks=len(plan.graph_chunks),
        summary_planned=plan.will_spawn_summary,
        wiki_planned=plan.will_spawn_wiki,
        summary_enqueued=summary_enqueued,
        question_batches_enqueued=question_enqueued,
        graph_chunks_enqueued=graph_enqueued,
        wiki_slot_owned=wiki_slot_owned,
    )
    return PostProcessFanoutResult(
        summary_enqueued=summary_enqueued,
        question_batches_enqueued=question_enqueued,
        graph_tasks_enqueued=graph_enqueued,
        wiki_trigger_enqueued=wiki_trigger_enqueued,
        wiki_slot_owned=wiki_slot_owned,
        auto_tag_enqueued=auto_tag_enqueued,
        wiki_enqueue_error=wiki_enqueue_error,
        unowned_slots=unowned_slots,
    )


def _try_enqueue(
    enqueuer: TaskEnqueuer | None, task: Task, *, label: str
) -> bool:
    if enqueuer is None:
        logger.warning("Cannot enqueue %s: task enqueuer is unavailable", label)
        return False
    try:
        enqueuer.enqueue(task)
    except Exception as error:
        logger.warning("Failed to enqueue %s: %s", label, error)
        return False
    return True


__all__ = ["PostProcessFanoutResult", "TaskEnqueuer", "enqueue_post_process_tasks"]
