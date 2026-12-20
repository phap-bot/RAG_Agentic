"""Bounded-concurrency batching for embedding model calls.

Ports ``internal/models/embedding/batch.go``. Provider implementations receive
the shared cancellation event so a failed chunk can stop sibling requests.
Original Go behavior is from Tencent/WeKnora (Copyright (c) Tencent Holdings
Limited. All rights reserved.); see the repository LICENSE.
"""

from __future__ import annotations

from concurrent.futures import Executor, Future, ThreadPoolExecutor, as_completed, wait
from contextvars import copy_context
import os
import re
import sys
from threading import Event, Lock, Thread
from typing import Protocol, Sequence, cast


class BatchEmbeddingModel(Protocol):
    def batch_embed(
        self, texts: Sequence[str], *, cancellation_event: Event
    ) -> list[list[float]]: ...


class EmbeddingCancelledError(RuntimeError):
    """Raised when the caller cancels an embedding batch."""


def _configured_batch_size() -> int:
    raw = os.getenv("BATCH_EMBED_SIZE", "") or "5"
    if re.fullmatch(r"[+-]?[0-9]+", raw) is None:
        raise ValueError(f"invalid BATCH_EMBED_SIZE {raw!r}: expected an integer")
    try:
        size = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"invalid BATCH_EMBED_SIZE {raw!r}: expected an integer"
        ) from exc
    if size > sys.maxsize or size < -sys.maxsize - 1:
        raise ValueError(f"invalid BATCH_EMBED_SIZE {raw!r}: integer out of range")
    if size <= 0:
        raise ValueError("BATCH_EMBED_SIZE must be greater than 0")
    return size


class BatchEmbedder:
    """Split texts into provider batches and run them through a shared executor."""

    def __init__(self, pool: Executor):
        self._pool = pool

    def batch_embed_with_pool(
        self,
        model: BatchEmbeddingModel,
        texts: Sequence[str] | None,
        *,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        batch_size = _configured_batch_size()
        if not texts:
            return []
        if cancellation_event is not None and cancellation_event.is_set():
            raise EmbeddingCancelledError("embedding batch canceled")

        batches = [
            (start, texts[start : start + batch_size])
            for start in range(0, len(texts), batch_size)
        ]
        canceled = Event()
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_forward_cancellation,
                args=(cancellation_event, canceled, stop_watcher),
                daemon=True,
            )
            watcher.start()

        def embed_chunk(
            start: int, chunk: Sequence[str]
        ) -> tuple[int, list[list[float]]]:
            if canceled.is_set():
                raise EmbeddingCancelledError("embedding batch canceled")
            vectors = model.batch_embed(chunk, cancellation_event=canceled)
            if len(vectors) != len(chunk):
                raise ValueError(
                    f"embedding model returned {len(vectors)} embeddings for {len(chunk)} inputs"
                )
            return start, vectors

        futures: list[Future[tuple[int, list[list[float]]]]] = []
        results: list[list[float] | None] = [None] * len(texts)
        first_error: BaseException | None = None
        try:
            for start, chunk in batches:
                task_context = copy_context()
                futures.append(
                    self._pool.submit(task_context.run, embed_chunk, start, chunk)
                )

            for future in as_completed(futures):
                try:
                    start, vectors = future.result()
                except BaseException as exc:
                    if cancellation_event is not None and cancellation_event.is_set():
                        first_error = EmbeddingCancelledError(
                            "embedding batch canceled"
                        )
                    else:
                        first_error = exc
                    canceled.set()
                    for sibling in futures:
                        sibling.cancel()
                    break
                for offset, vector in enumerate(vectors):
                    results[start + offset] = vector

            if first_error is not None:
                wait(futures)
                raise first_error
            if cancellation_event is not None and cancellation_event.is_set():
                canceled.set()
                raise EmbeddingCancelledError("embedding batch canceled")
            return cast(list[list[float]], results)
        except BaseException:
            canceled.set()
            for future in futures:
                future.cancel()
            wait(futures)
            raise
        finally:
            canceled.set()
            stop_watcher.set()
            if watcher is not None:
                watcher.join()


_DEFAULT_POOLER: BatchEmbedder | None = None
_DEFAULT_POOLER_LOCK = Lock()


def default_batch_embedder() -> BatchEmbedder:
    """Return the process-shared embedding pool, matching Go container wiring."""
    global _DEFAULT_POOLER
    with _DEFAULT_POOLER_LOCK:
        if _DEFAULT_POOLER is None:
            raw = os.getenv("CONCURRENCY_POOL_SIZE", "") or "5"
            if re.fullmatch(r"[+-]?[0-9]+", raw) is None:
                raise ValueError(
                    f"invalid CONCURRENCY_POOL_SIZE {raw!r}: expected an integer"
                )
            try:
                workers = int(raw)
            except ValueError as exc:
                raise ValueError(
                    f"invalid CONCURRENCY_POOL_SIZE {raw!r}: expected an integer"
                ) from exc
            if workers <= 0 or workers > sys.maxsize:
                raise ValueError("CONCURRENCY_POOL_SIZE must be greater than 0")
            _DEFAULT_POOLER = BatchEmbedder(
                ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="embedding-batch"
                )
            )
        return _DEFAULT_POOLER


def _forward_cancellation(source: Event, target: Event, stop: Event) -> None:
    while not stop.is_set():
        if source.wait(0.01):
            target.set()
            return
