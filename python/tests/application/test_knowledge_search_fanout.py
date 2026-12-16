from threading import Event, Lock, Timer
import time

import pytest

from rag_agentic.application.knowledge_search_fanout import (
    ExecutableStoreGroup,
    GroupRetrieveOutcome,
    RetrievalCancelledError,
    VectorRetrievalUnavailableError,
    retrieve_from_store_groups,
)
from rag_agentic.application.knowledge_search_groups import StoreGroup
from rag_agentic.application.knowledge_search_groups import ImageRecall
from rag_agentic.application.knowledge_search_normalization import RetrieverResultBatch
from rag_agentic.application.knowledge_search_plan import (
    KnowledgeBaseSearchInfo,
    RetrievalRequest,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit


def group(index, retriever, *, engine="postgres", top_k=5):
    kb = KnowledgeBaseSearchInfo(f"kb-{index}", index + 1)
    store_group = StoreGroup(f"store-{index}", index + 1, (kb,))
    request = RetrievalRequest(
        query="question",
        knowledge_base_ids=(kb.id,),
        top_k=1,
        threshold=0.0,
        retriever_type="vector",
        embedding=(0.1,),
    )
    return ExecutableStoreGroup(
        store_group,
        (request,),
        retriever,
        top_k=top_k,
    )


def result(engine, retriever_type="vector", score=0.8, identifier="hit"):
    hit = SearchIndexHit(identifier, "knowledge", "kb", score)
    return RetrieverResultBatch(engine, retriever_type, (hit,))


class RetrieverStub:
    def __init__(self, outcome=None, *, callback=None):
        self.outcome = outcome or GroupRetrieveOutcome()
        self.callback = callback
        self.calls = []

    def retrieve(self, requests, *, timeout_seconds, cancellation_event):
        self.calls.append((tuple(requests), timeout_seconds, cancellation_event))
        if self.callback is not None:
            return self.callback(requests, timeout_seconds, cancellation_event)
        return self.outcome


def test_empty_and_single_group_fast_paths():
    assert retrieve_from_store_groups([]) == ()
    retriever = RetrieverStub(GroupRetrieveOutcome((result("postgres"),)))

    output = retrieve_from_store_groups([group(0, retriever)], top_k=27)

    assert output[0].hits[0].score == 0.8
    assert retriever.calls[0][0][0].top_k == 27
    assert retriever.calls[0][1] == 30.0


def test_multiple_groups_obey_concurrency_cap_and_normalize_mixed_engine_scores():
    lock = Lock()
    active = 0
    max_active = 0

    def retrieve(index):
        def call(_requests, _timeout, _cancel):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return GroupRetrieveOutcome(
                (result("postgres" if index == 0 else "qdrant", score=1.2, identifier=f"h{index}"),)
            )

        return RetrieverStub(callback=call)

    groups = [group(index, retrieve(index)) for index in range(5)]
    output = retrieve_from_store_groups(groups, max_concurrency=2, timeout_seconds=1)

    assert max_active == 2
    assert len(output) == 5
    assert [batch.hits[0].score for batch in output] == [1.0] * 5


def test_partial_error_with_results_is_retained_and_warned(caplog):
    partial = GroupRetrieveOutcome(
        (result("postgres", identifier="partial"),), RuntimeError("one retriever failed")
    )
    healthy = GroupRetrieveOutcome((result("qdrant", identifier="healthy"),))

    output = retrieve_from_store_groups(
        [group(0, RetrieverStub(partial)), group(1, RetrieverStub(healthy))]
    )

    assert {batch.hits[0].chunk_id for batch in output} == {"partial", "healthy"}
    assert "partial results" in caplog.text


def test_fanout_refills_image_rows_then_filters_stale_images_before_return():
    calls = []
    initial = GroupRetrieveOutcome(
        (
            RetrieverResultBatch(
                "postgres",
                "vector",
                (SearchIndexHit("image-1", "knowledge", "kb-0", 0.9, source_type=3),
                 SearchIndexHit("image-2", "knowledge", "kb-0", 0.8, source_type=3)),
            ),
        )
    )
    expanded = GroupRetrieveOutcome(
        (
            RetrieverResultBatch(
                "postgres",
                "vector",
                (
                    SearchIndexHit("image-1", "knowledge", "kb-0", 0.9, source_type=3),
                    SearchIndexHit("image-2", "knowledge", "kb-0", 0.8, source_type=3),
                    SearchIndexHit("text-1", "knowledge", "kb-0", 0.7),
                    SearchIndexHit("text-2", "knowledge", "kb-0", 0.6),
                ),
            ),
        )
    )

    def answer(requests, _timeout, _cancel):
        calls.append(requests[0].top_k)
        return initial if requests[0].top_k == 2 else expanded

    executable = group(0, RetrieverStub(callback=answer), top_k=2)
    output = retrieve_from_store_groups([executable])

    assert calls == [2, 4]
    assert [hit.chunk_id for hit in output[0].hits] == ["text-1", "text-2"]
    assert [hit.vector_score for hit in output[0].hits] == [0.7, 0.6]


def test_opted_in_image_vectors_survive_and_keep_raw_vector_score():
    image_result = RetrieverResultBatch(
        "postgres",
        "vector",
        (
            SearchIndexHit("image", "knowledge", "kb-0", 0.25, source_type=3),
            SearchIndexHit("text", "knowledge", "kb-0", 0.31),
        ),
    )
    executable = group(
        0,
        RetrieverStub(GroupRetrieveOutcome((image_result,))),
        top_k=2,
    )
    executable = ExecutableStoreGroup(
        executable.group,
        executable.base_requests,
        executable.retriever,
        ImageRecall(frozenset({"kb-0"}), vector_threshold=0.3),
        top_k=2,
    )

    output = retrieve_from_store_groups([executable])

    assert [hit.chunk_id for hit in output[0].hits] == ["image", "text"]
    assert [hit.vector_score for hit in output[0].hits] == [0.25, 0.31]


def test_empty_result_error_fails_whole_fanout_with_stable_message():
    groups = [
        group(0, RetrieverStub(GroupRetrieveOutcome(error=RuntimeError("private detail")))),
        group(1, RetrieverStub(GroupRetrieveOutcome((result("qdrant"),)))),
    ]

    with pytest.raises(VectorRetrievalUnavailableError, match="one or more bound stores") as error:
        retrieve_from_store_groups(groups)

    assert "private detail" not in str(error.value)


def test_timeout_signals_running_group_and_returns_unavailable_error():
    observed = Event()

    def wait_for_cancel(_requests, _timeout, cancellation_event):
        cancellation_event.wait(1)
        observed.set()
        return GroupRetrieveOutcome()

    groups = [
        group(0, RetrieverStub(callback=wait_for_cancel)),
        group(1, RetrieverStub(GroupRetrieveOutcome((result("qdrant"),)))),
    ]

    with pytest.raises(VectorRetrievalUnavailableError, match="timed out"):
        retrieve_from_store_groups(groups, timeout_seconds=0.05)

    assert observed.wait(1)


def test_caller_cancellation_is_distinct_from_store_failure():
    canceled = Event()

    def wait_for_cancel(_requests, _timeout, cancellation_event):
        cancellation_event.wait(1)
        return GroupRetrieveOutcome()

    groups = [
        group(0, RetrieverStub(callback=wait_for_cancel)),
        group(1, RetrieverStub(callback=wait_for_cancel)),
    ]
    timer = Timer(0.04, canceled.set)
    timer.start()
    try:
        with pytest.raises(RetrievalCancelledError):
            retrieve_from_store_groups(groups, cancellation_event=canceled)
    finally:
        timer.cancel()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"timeout_seconds": 0}, "timeout_seconds"),
        ({"max_concurrency": 0}, "max_concurrency"),
    ],
)
def test_fanout_rejects_non_positive_limits(kwargs, message):
    with pytest.raises(ValueError, match=message):
        retrieve_from_store_groups([group(0, RetrieverStub())], **kwargs)
