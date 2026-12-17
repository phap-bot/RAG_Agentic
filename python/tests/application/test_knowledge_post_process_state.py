import pytest

from rag_agentic.application.knowledge_post_process_state import (
    PostProcessAction,
    count_unowned_subtask_slots,
    decide_post_process_action,
)


@pytest.mark.parametrize("status", ["cancelled", "deleting"])
def test_aborted_records_never_spawn_or_retry_tasks(status):
    assert decide_post_process_action(
        status, expected_subtasks=3, wiki_enabled=True
    ) is PostProcessAction.SKIP_ABORTED


def test_finalizing_wiki_delivery_retries_trigger_before_generic_skip():
    assert decide_post_process_action(
        "finalizing", expected_subtasks=4, wiki_enabled=True
    ) is PostProcessAction.RETRY_WIKI_TRIGGER


def test_finalizing_without_wiki_is_a_non_processing_duplicate():
    assert decide_post_process_action(
        "finalizing", expected_subtasks=2, wiki_enabled=False
    ) is PostProcessAction.SKIP_NON_PROCESSING


def test_processing_without_enrichment_uses_atomic_empty_completion():
    assert decide_post_process_action(
        "processing", expected_subtasks=0, wiki_enabled=False
    ) is PostProcessAction.COMPLETE_WITHOUT_SUBTASKS


def test_processing_with_work_seeds_finalizing_before_fanout():
    assert decide_post_process_action(
        "processing", expected_subtasks=1, wiki_enabled=False
    ) is PostProcessAction.ENTER_FINALIZING


def test_unknown_and_terminal_statuses_skip_fanout():
    for status in ("completed", "failed", "pending", "unexpected"):
        assert decide_post_process_action(
            status, expected_subtasks=1, wiki_enabled=False
        ) is PostProcessAction.SKIP_NON_PROCESSING


def test_reconcile_counts_only_slots_that_no_task_owns():
    assert count_unowned_subtask_slots(
        question_batches=3,
        graph_chunks=2,
        summary_planned=True,
        wiki_planned=True,
        summary_enqueued=True,
        question_batches_enqueued=2,
        graph_chunks_enqueued=0,
        wiki_slot_owned=True,
    ) == 3


def test_best_effort_autotag_is_not_part_of_owned_slot_accounting():
    assert count_unowned_subtask_slots(
        question_batches=0,
        graph_chunks=0,
        summary_planned=False,
        wiki_planned=False,
        summary_enqueued=False,
        question_batches_enqueued=0,
        graph_chunks_enqueued=0,
        wiki_slot_owned=False,
    ) == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"question_batches_enqueued": 2},
        {"graph_chunks_enqueued": 2},
        {"summary_enqueued": True},
        {"wiki_slot_owned": True},
    ],
)
def test_invalid_ownership_accounting_fails_fast(overrides):
    values = {
        "question_batches": 1,
        "graph_chunks": 1,
        "summary_planned": False,
        "wiki_planned": False,
        "summary_enqueued": False,
        "question_batches_enqueued": 0,
        "graph_chunks_enqueued": 0,
        "wiki_slot_owned": False,
    }
    values.update(overrides)
    with pytest.raises(ValueError):
        count_unowned_subtask_slots(**values)


def test_negative_expected_count_is_rejected():
    with pytest.raises(ValueError):
        decide_post_process_action(
            "processing", expected_subtasks=-1, wiki_enabled=False
        )
