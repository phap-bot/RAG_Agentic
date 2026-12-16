"""Bounded retrieval execution across independently configured stores.

Ports the store fan-out failure policy from
``internal/application/service/knowledgebase_search_fanout.go``. Injected
retrievers must honor their timeout and cancellation event in I/O operations.
"""

from __future__ import annotations

from concurrent.futures import Future, FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
import logging
from threading import Event, Lock
import time
from typing import Protocol, Sequence

from rag_agentic.application.knowledge_search_groups import ImageRecall, StoreGroup, params_with_top_k
from rag_agentic.application.knowledge_search_image_recall import (
    filter_image_hits,
    refill_dropped_image_rows,
)
from rag_agentic.application.knowledge_search_normalization import (
    RetrieverResultBatch,
    normalize_multi_store_scores,
)
from rag_agentic.application.knowledge_search_plan import RetrievalRequest

logger = logging.getLogger(__name__)
DEFAULT_MULTI_STORE_RETRIEVE_TIMEOUT_SECONDS = 30.0
DEFAULT_MULTI_STORE_FANOUT_LIMIT = 4


@dataclass(frozen=True, slots=True)
class GroupRetrieveOutcome:
    """A retriever can return useful results alongside a partial failure."""

    results: tuple[RetrieverResultBatch, ...] = ()
    error: Exception | None = None


class StoreRetriever(Protocol):
    def retrieve(
        self,
        requests: Sequence[RetrievalRequest],
        *,
        timeout_seconds: float,
        cancellation_event: Event,
    ) -> GroupRetrieveOutcome: ...


@dataclass(frozen=True, slots=True)
class ExecutableStoreGroup:
    group: StoreGroup
    base_requests: tuple[RetrievalRequest, ...]
    retriever: StoreRetriever
    image_recall: ImageRecall = ImageRecall()
    top_k: int = 0

    def requests(self, top_k: int | None = None) -> tuple[RetrievalRequest, ...]:
        return params_with_top_k(
            self.base_requests,
            self.top_k if top_k is None else top_k,
            self.image_recall,
        )


class RetrievalCancelledError(RuntimeError):
    """The caller cancelled retrieval before every store group completed."""


class VectorRetrievalUnavailableError(RuntimeError):
    """A required store group failed without returning any usable results."""


class StoreGroupTimeoutError(TimeoutError):
    """A store group's retrieval exceeded its configured deadline."""


def retrieve_from_store_groups(
    groups: Sequence[ExecutableStoreGroup],
    *,
    timeout_seconds: float = DEFAULT_MULTI_STORE_RETRIEVE_TIMEOUT_SECONDS,
    max_concurrency: int = DEFAULT_MULTI_STORE_FANOUT_LIMIT,
    cancellation_event: Event | None = None,
    top_k: int | None = None,
) -> tuple[RetrieverResultBatch, ...]:
    """Retrieve with bounded concurrency, partial-result retention, and normalization."""
    if not groups:
        return ()
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if max_concurrency <= 0:
        raise ValueError("max_concurrency must be positive")

    parent_cancel = cancellation_event or Event()
    if parent_cancel.is_set():
        raise RetrievalCancelledError("retrieval was cancelled")

    if len(groups) == 1:
        outcome = _retrieve_one(groups[0], timeout_seconds, parent_cancel, top_k)
        if outcome.error is not None and not outcome.results:
            if parent_cancel.is_set():
                raise RetrievalCancelledError("retrieval was cancelled") from outcome.error
            raise VectorRetrievalUnavailableError(
                "vector retrieval failed for a store group"
            ) from outcome.error
        if outcome.error is not None:
            _log_partial(groups[0], outcome)
        return tuple(batch for batch in outcome.results if batch is not None)

    worker_cancel = [Event() for _ in groups]
    started_at: dict[int, float] = {}
    start_lock = Lock()
    results_by_group: list[list[RetrieverResultBatch]] = [[] for _ in groups]
    executor = ThreadPoolExecutor(
        max_workers=min(max_concurrency, len(groups)),
        thread_name_prefix="knowledge-retrieve",
    )
    futures: dict[Future[GroupRetrieveOutcome], int] = {}

    def run(index: int) -> GroupRetrieveOutcome:
        with start_lock:
            started_at[index] = time.monotonic()
        return _retrieve_one(groups[index], timeout_seconds, worker_cancel[index], top_k)

    for index in range(len(groups)):
        futures[executor.submit(run, index)] = index

    pending = set(futures)
    try:
        while pending:
            if parent_cancel.is_set():
                raise RetrievalCancelledError("retrieval was cancelled")
            completed, still_pending = wait(
                pending,
                timeout=min(0.05, timeout_seconds),
                return_when=FIRST_COMPLETED,
            )
            now = time.monotonic()
            for future in still_pending:
                index = futures[future]
                with start_lock:
                    started = started_at.get(index)
                if started is not None and now - started >= timeout_seconds:
                    worker_cancel[index].set()
                    raise StoreGroupTimeoutError("a store group exceeded its retrieval timeout")

            for future in completed:
                pending.remove(future)
                index = futures[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    outcome = GroupRetrieveOutcome(error=exc)
                if outcome.error is not None and not outcome.results:
                    raise outcome.error
                if outcome.error is not None:
                    _log_partial(groups[index], outcome)
                results_by_group[index].extend(
                    batch for batch in outcome.results if batch is not None
                )

        normalized = normalize_multi_store_scores(results_by_group)
        return tuple(batch for group in normalized for batch in group)
    except RetrievalCancelledError:
        _cancel_siblings(worker_cancel, pending)
        raise
    except Exception as exc:
        _cancel_siblings(worker_cancel, pending)
        if parent_cancel.is_set():
            raise RetrievalCancelledError("retrieval was cancelled") from exc
        if isinstance(exc, StoreGroupTimeoutError):
            message = "vector retrieval timed out for one or more bound stores"
        else:
            message = "vector retrieval failed for one or more bound stores"
        raise VectorRetrievalUnavailableError(message) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _retrieve_one(
    group: ExecutableStoreGroup,
    timeout_seconds: float,
    cancellation_event: Event,
    top_k: int | None,
) -> GroupRetrieveOutcome:
    if cancellation_event.is_set():
        return GroupRetrieveOutcome(error=RetrievalCancelledError("retrieval was cancelled"))
    deadline = time.monotonic() + timeout_seconds
    try:
        requests = group.requests(top_k)
        outcome = group.retriever.retrieve(
            requests,
            timeout_seconds=timeout_seconds,
            cancellation_event=cancellation_event,
        )
        if not isinstance(outcome, GroupRetrieveOutcome):
            raise TypeError("retriever must return GroupRetrieveOutcome")
        if not outcome.results:
            return outcome

        def refill(request: RetrievalRequest) -> RetrieverResultBatch | None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise StoreGroupTimeoutError("store group deadline expired during image refill")
            expanded = group.retriever.retrieve(
                (request,),
                timeout_seconds=remaining,
                cancellation_event=cancellation_event,
            )
            if not isinstance(expanded, GroupRetrieveOutcome):
                raise TypeError("retriever must return GroupRetrieveOutcome")
            if expanded.error is not None:
                raise expanded.error
            if len(expanded.results) != 1 or expanded.results[0] is None:
                raise RuntimeError(
                    f"expected one refill result set, got {len(expanded.results)}"
                )
            return expanded.results[0]

        refilled = refill_dropped_image_rows(
            requests,
            outcome.results,
            group.image_recall,
            refill,
        )
        admitted = filter_image_hits(refilled, group.image_recall)
        error = outcome.error
        if time.monotonic() > deadline:
            error = error or StoreGroupTimeoutError("store group retrieval deadline expired")
        return replace(outcome, results=admitted, error=error)
    except Exception as exc:
        return GroupRetrieveOutcome(error=exc)


def _cancel_siblings(events: Sequence[Event], pending: set[Future]) -> None:
    for event in events:
        event.set()
    for future in pending:
        future.cancel()


def _log_partial(group: ExecutableStoreGroup, outcome: GroupRetrieveOutcome) -> None:
    logger.warning(
        "retrieval returned partial results tenant_id=%s kb_count=%s store_kind=%s result_sets=%s error=%s",
        group.group.owner_tenant_id,
        len(group.group.knowledge_bases),
        "bound" if group.group.store_id else "env",
        len(outcome.results),
        outcome.error,
    )


__all__ = [
    "DEFAULT_MULTI_STORE_FANOUT_LIMIT",
    "DEFAULT_MULTI_STORE_RETRIEVE_TIMEOUT_SECONDS",
    "ExecutableStoreGroup",
    "GroupRetrieveOutcome",
    "RetrievalCancelledError",
    "StoreGroupTimeoutError",
    "StoreRetriever",
    "VectorRetrievalUnavailableError",
    "retrieve_from_store_groups",
]
