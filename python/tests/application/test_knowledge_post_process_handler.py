import json

import pytest

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessDependencies,
    KnowledgePostProcessPolicy,
    handle_knowledge_post_process_task,
)
from rag_agentic.application.knowledge_post_process_state import PostProcessAction
from rag_agentic.application.knowledge_search_hydration import ChunkRecord


def _payload(**overrides):
    value = {
        "tenant_id": 3,
        "knowledge_id": "doc-1",
        "knowledge_base_id": "kb-1",
        "language": "vi-VN",
        "attempt": 4,
    }
    value.update(overrides)
    return json.dumps(value).encode()


def _knowledge(status="processing", **overrides):
    value = {
        "id": "doc-1",
        "tenant_id": 3,
        "knowledge_base_id": "kb-1",
        "parse_status": status,
    }
    value.update(overrides)
    return value


def _kb(**overrides):
    value = {
        "id": "kb-1",
        "tenant_id": 3,
        "summary_model_id": "summary-model",
    }
    value.update(overrides)
    return value


def _policy(**overrides):
    value = {
        "summary_enabled": True,
        "question_generation_enabled": False,
        "needs_embedding_model": False,
        "graph_enabled": False,
        "wiki_auto_generate_enabled": False,
        "wiki_indexing_enabled": False,
        "auto_tag_enabled": False,
    }
    value.update(overrides)
    return KnowledgePostProcessPolicy(**value)


class MemoryRepository:
    def __init__(
        self, *, knowledge=None, kb=None, chunks=(), promoted=True, release_failures=0
    ):
        self.knowledge = knowledge
        self.kb = kb
        self.chunks = list(chunks)
        self.promoted = promoted
        self.release_failures = release_failures
        self.calls = []
        self.summary_status = []

    def get_knowledge_by_id_only(self, knowledge_id):
        self.calls.append(("get_knowledge", knowledge_id))
        return self.knowledge

    def get_knowledge_base_by_id_only(self, knowledge_base_id):
        self.calls.append(("get_kb", knowledge_base_id))
        return self.kb

    def list_chunks_by_knowledge_id_and_types(
        self, tenant_id, knowledge_id, chunk_types
    ):
        self.calls.append(("list_chunks", tenant_id, knowledge_id, tuple(chunk_types)))
        return self.chunks

    def complete_processing_without_subtasks(self, tenant_id, knowledge_id):
        self.calls.append(("complete_empty", tenant_id, knowledge_id))
        return self.promoted

    def set_finalizing(self, tenant_id, knowledge_id, expected_subtasks):
        self.calls.append(
            ("set_finalizing", tenant_id, knowledge_id, expected_subtasks)
        )
        return self.promoted

    def seed_finalizing_with_wiki_op(
        self, tenant_id, knowledge_id, knowledge_base_id, expected_subtasks, pending_op
    ):
        self.calls.append(
            (
                "seed_wiki",
                tenant_id,
                knowledge_id,
                knowledge_base_id,
                expected_subtasks,
                pending_op,
            )
        )
        return self.promoted

    def release_subtask_slot(self, tenant_id, knowledge_id, attempt):
        self.calls.append(("release", tenant_id, knowledge_id, attempt))
        if self.release_failures:
            self.release_failures -= 1
            raise RuntimeError("transient finalize error")

    def update_summary_status(self, tenant_id, knowledge_id, status):
        self.summary_status.append((tenant_id, knowledge_id, status))


class RecordingEnqueuer:
    def __init__(self, fail=()):
        self.fail = set(fail)
        self.tasks = []

    def enqueue(self, task):
        if task.type in self.fail:
            raise RuntimeError(f"failed {task.type}")
        self.tasks.append(task)
        return object()


def _dependencies(
    repo, enqueuer, policy=None, latest_attempt=None, profile_refresh=None
):
    return KnowledgePostProcessDependencies(
        repository=repo,
        task_enqueuer=enqueuer,
        resolve_policy=lambda _knowledge, _kb: policy or _policy(),
        latest_attempt=latest_attempt,
        request_knowledge_base_profile_refresh=profile_refresh,
    )


def _chunk(**overrides):
    value = {
        "id": "chunk-1",
        "knowledge_id": "doc-1",
        "content": "Substantive text",
        "knowledge_base_id": "kb-1",
        "tenant_id": 3,
    }
    value.update(overrides)
    return ChunkRecord(**value)


def test_missing_knowledge_is_an_acknowledged_noop():
    repo = MemoryRepository(kb=_kb())
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, RecordingEnqueuer())
    )
    assert result.action == "knowledge_missing"
    assert repo.calls == [("get_knowledge", "doc-1")]


@pytest.mark.parametrize(
    "bad_knowledge",
    [
        _knowledge(tenant_id=9),
        _knowledge(knowledge_base_id="kb-other"),
        _knowledge(id="doc-other"),
    ],
)
def test_changed_document_binding_is_permanent_failure(bad_knowledge):
    repo = MemoryRepository(knowledge=bad_knowledge, kb=_kb())
    with pytest.raises(SkipRetryError, match="binding changed"):
        handle_knowledge_post_process_task(
            _payload(), _dependencies(repo, RecordingEnqueuer())
        )


def test_superseded_attempt_skips_before_listing_chunks():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb())
    result = handle_knowledge_post_process_task(
        _payload(),
        _dependencies(repo, RecordingEnqueuer(), latest_attempt=lambda _kid: 5),
    )
    assert result.action == "attempt_superseded"
    assert not any(call[0] == "list_chunks" for call in repo.calls)


@pytest.mark.parametrize("status", ["cancelled", "deleting"])
def test_aborted_knowledge_skips_before_loading_chunks(status):
    repo = MemoryRepository(knowledge=_knowledge(status), kb=_kb())
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, RecordingEnqueuer())
    )
    assert result.action is PostProcessAction.SKIP_ABORTED
    assert not any(call[0] == "list_chunks" for call in repo.calls)


def test_zero_enrichment_tasks_complete_with_compare_and_swap():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb(), chunks=())
    policy = _policy(summary_enabled=True)
    refreshes = []
    result = handle_knowledge_post_process_task(
        _payload(lf_traceparent="00-parent"),
        _dependencies(
            repo,
            RecordingEnqueuer(),
            policy,
            profile_refresh=lambda kb, language, tracing: refreshes.append(
                (kb["id"], language, tracing)
            ),
        ),
    )
    assert result.action is PostProcessAction.COMPLETE_WITHOUT_SUBTASKS
    assert result.completed
    assert ("complete_empty", 3, "doc-1") in repo.calls
    assert not any(call[0] == "set_finalizing" for call in repo.calls)
    assert refreshes == [("kb-1", "vi-VN", {"lf_traceparent": "00-parent"})]


def test_finalizing_wiki_retry_enqueues_only_debounced_trigger():
    repo = MemoryRepository(knowledge=_knowledge("finalizing"), kb=_kb(), chunks=())
    enqueuer = RecordingEnqueuer()
    policy = _policy(wiki_auto_generate_enabled=True, wiki_indexing_enabled=True)
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, policy)
    )
    assert result.action is PostProcessAction.RETRY_WIKI_TRIGGER
    assert [task.type for task in enqueuer.tasks] == ["wiki:ingest"]
    assert not any(call[0] in {"seed_wiki", "set_finalizing"} for call in repo.calls)


def test_finalizing_wiki_index_retries_even_when_autogeneration_is_disabled():
    repo = MemoryRepository(knowledge=_knowledge("finalizing"), kb=_kb(), chunks=())
    enqueuer = RecordingEnqueuer()
    policy = _policy(wiki_indexing_enabled=True)
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, policy)
    )
    assert result.action is PostProcessAction.RETRY_WIKI_TRIGGER
    assert [task.type for task in enqueuer.tasks] == ["wiki:ingest"]


def test_processing_handoff_precedes_summary_enqueue():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb(), chunks=[_chunk()])
    enqueuer = RecordingEnqueuer()
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, _policy())
    )
    assert result.action is PostProcessAction.ENTER_FINALIZING
    assert repo.calls.index(("set_finalizing", 3, "doc-1", 1)) < len(repo.calls)
    assert result.fanout is not None and result.fanout.summary_enqueued
    assert [task.type for task in enqueuer.tasks] == ["summary:generation"]


def test_wiki_state_and_durable_op_are_seeded_atomically_before_fanout():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb(), chunks=[_chunk()])
    enqueuer = RecordingEnqueuer()
    policy = _policy(wiki_auto_generate_enabled=True, wiki_indexing_enabled=True)
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, policy)
    )
    seed = next(call for call in repo.calls if call[0] == "seed_wiki")
    assert seed[1:5] == (3, "doc-1", "kb-1", 2)
    assert seed[5] == {
        "op": "ingest",
        "knowledge_id": "doc-1",
        "language": "vi-VN",
        "attempt": 4,
    }
    assert result.fanout is not None and result.fanout.wiki_slot_owned
    assert result.fanout.unowned_slots == 0
    assert repo.summary_status == [(3, "doc-1", "pending")]


def test_nonpromoted_handoff_does_not_enqueue_or_release_slots():
    repo = MemoryRepository(
        knowledge=_knowledge(), kb=_kb(), chunks=[_chunk()], promoted=False
    )
    enqueuer = RecordingEnqueuer()
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, _policy())
    )
    assert result.action == "knowledge_no_longer_processing"
    assert not enqueuer.tasks
    assert not any(call[0] == "release" for call in repo.calls)


def test_failed_summary_enqueue_releases_its_slot():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb(), chunks=[_chunk()])
    enqueuer = RecordingEnqueuer(fail={"summary:generation"})
    result = handle_knowledge_post_process_task(
        _payload(), _dependencies(repo, enqueuer, _policy())
    )
    assert result.fanout is not None and result.fanout.unowned_slots == 1
    assert repo.calls.count(("release", 3, "doc-1", 4)) == 1
    assert repo.summary_status == [(3, "doc-1", "pending"), (3, "doc-1", "failed")]


def test_slot_release_retries_transient_errors_with_bounded_backoff():
    repo = MemoryRepository(
        knowledge=_knowledge(),
        kb=_kb(),
        chunks=[_chunk()],
        release_failures=2,
    )
    delays = []
    result = handle_knowledge_post_process_task(
        _payload(),
        KnowledgePostProcessDependencies(
            repository=repo,
            task_enqueuer=RecordingEnqueuer(fail={"summary:generation"}),
            resolve_policy=lambda _knowledge, _kb: _policy(),
            sleep=delays.append,
        ),
    )
    assert result.fanout is not None and result.fanout.unowned_slots == 1
    assert repo.calls.count(("release", 3, "doc-1", 4)) == 3
    assert delays == [0.2, 0.4]


def test_bad_chunk_ownership_skips_retry_without_state_transition():
    repo = MemoryRepository(
        knowledge=_knowledge(), kb=_kb(), chunks=[_chunk(tenant_id=8)]
    )
    with pytest.raises(SkipRetryError, match="chunk binding changed"):
        handle_knowledge_post_process_task(
            _payload(), _dependencies(repo, RecordingEnqueuer(), _policy())
        )
    assert not any(call[0] == "set_finalizing" for call in repo.calls)


def test_wiki_trigger_error_is_returned_after_releasing_other_shortfalls():
    repo = MemoryRepository(knowledge=_knowledge(), kb=_kb(), chunks=[_chunk()])
    enqueuer = RecordingEnqueuer(fail={"summary:generation", "wiki:ingest"})
    policy = _policy(wiki_auto_generate_enabled=True, wiki_indexing_enabled=True)
    with pytest.raises(RuntimeError, match="enqueue wiki ingest trigger"):
        handle_knowledge_post_process_task(
            _payload(), _dependencies(repo, enqueuer, policy)
        )
    assert repo.calls.count(("release", 3, "doc-1", 4)) == 1
