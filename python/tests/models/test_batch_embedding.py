from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
import sys
import time

import pytest

from rag_agentic.models.batch_embedding import (
    BatchEmbedder,
    EmbeddingCancelledError,
)


class RecordingEmbedder:
    def __init__(self, delay_by_text=None):
        self.calls = []
        self.delay_by_text = delay_by_text or {}
        self.lock = Lock()

    def batch_embed(self, texts, *, cancellation_event=None):
        with self.lock:
            self.calls.append(list(texts))
        delay = max((self.delay_by_text.get(text, 0) for text in texts), default=0)
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            if cancellation_event is not None and cancellation_event.is_set():
                raise RuntimeError("embedding canceled")
            time.sleep(0.002)
        return [[float(text)] for text in texts]


def test_batch_embedder_chunks_concurrently_and_preserves_input_order(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "2")
    model = RecordingEmbedder(delay_by_text={"1": 0.04, "3": 0.01})
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = BatchEmbedder(pool).batch_embed_with_pool(
            model, ["0", "1", "2", "3", "4"]
        )

    assert results == [[0.0], [1.0], [2.0], [3.0], [4.0]]
    assert sorted(map(len, model.calls)) == [1, 2, 2]


@pytest.mark.parametrize("value", ["0", "-1", "not-an-int"])
def test_batch_embedder_rejects_invalid_chunk_size_before_provider_call(
    monkeypatch, value
):
    monkeypatch.setenv("BATCH_EMBED_SIZE", value)
    model = RecordingEmbedder()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(ValueError):
            BatchEmbedder(pool).batch_embed_with_pool(model, ["text"])
    assert model.calls == []


def test_batch_embedder_uses_five_as_default_chunk_size(monkeypatch):
    monkeypatch.delenv("BATCH_EMBED_SIZE", raising=False)
    model = RecordingEmbedder()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = BatchEmbedder(pool).batch_embed_with_pool(
            model, [str(index) for index in range(12)]
        )

    assert len(results) == 12
    assert sorted(map(len, model.calls)) == [2, 5, 5]


def test_batch_embedder_accepts_maximum_platform_integer_batch_size(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", str(sys.maxsize))
    model = RecordingEmbedder()
    with ThreadPoolExecutor(max_workers=1) as pool:
        results = BatchEmbedder(pool).batch_embed_with_pool(
            model, ["1", "2", "3"]
        )

    assert results == [[1.0], [2.0], [3.0]]
    assert model.calls == [["1", "2", "3"]]


def test_batch_embedder_returns_no_partial_results_on_model_error(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")

    class FailingModel(RecordingEmbedder):
        def batch_embed(self, texts, *, cancellation_event=None):
            if texts == ["fail"]:
                raise ConnectionError("provider down")
            return super().batch_embed(texts, cancellation_event=cancellation_event)

    model = FailingModel()
    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(ConnectionError, match="provider down"):
            BatchEmbedder(pool).batch_embed_with_pool(model, ["fail", "sibling"])


def test_batch_embedder_rejects_result_count_mismatch(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")

    class ShortModel(RecordingEmbedder):
        def batch_embed(self, texts, *, cancellation_event=None):
            return []

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(
            ValueError, match="embedding model returned 0 embeddings for 1 inputs"
        ):
            BatchEmbedder(pool).batch_embed_with_pool(ShortModel(), ["text"])


def test_batch_embedder_propagates_cancellation_to_running_sibling(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")
    peer_started = Event()

    class OverlappingModel(RecordingEmbedder):
        def batch_embed(self, texts, *, cancellation_event=None):
            if texts == ["fail"]:
                assert peer_started.wait(timeout=2)
                raise ConnectionError("provider down")
            peer_started.set()
            assert cancellation_event is not None
            assert cancellation_event.wait(timeout=2)
            raise RuntimeError("embedding canceled")

    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(ConnectionError, match="provider down"):
            BatchEmbedder(pool).batch_embed_with_pool(
                OverlappingModel(), ["fail", "sibling"]
            )


def test_batch_embedder_cancels_running_sibling_on_result_count_mismatch(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")
    peer_started = Event()

    class OverlappingModel(RecordingEmbedder):
        def batch_embed(self, texts, *, cancellation_event=None):
            if texts == ["mismatch"]:
                assert peer_started.wait(timeout=2)
                return []
            peer_started.set()
            assert cancellation_event is not None
            assert cancellation_event.wait(timeout=2)
            raise RuntimeError("sibling canceled")

    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(
            ValueError, match="embedding model returned 0 embeddings for 1 inputs"
        ):
            BatchEmbedder(pool).batch_embed_with_pool(
                OverlappingModel(), ["mismatch", "sibling"]
            )


def test_batch_embedder_propagates_caller_cancellation(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "1")
    caller_cancellation = Event()
    started = Event()

    class WaitingModel(RecordingEmbedder):
        def batch_embed(self, texts, *, cancellation_event=None):
            started.set()
            assert cancellation_event is not None
            assert cancellation_event.wait(timeout=2)
            raise RuntimeError("provider request canceled")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with ThreadPoolExecutor(max_workers=1) as caller:
            pending = caller.submit(
                BatchEmbedder(pool).batch_embed_with_pool,
                WaitingModel(),
                ["text"],
                cancellation_event=caller_cancellation,
            )
            assert started.wait(timeout=2)
            caller_cancellation.set()
            with pytest.raises(
                EmbeddingCancelledError, match="embedding batch canceled"
            ):
                pending.result(timeout=2)


def test_batch_embedder_empty_input_does_not_call_model(monkeypatch):
    monkeypatch.setenv("BATCH_EMBED_SIZE", "5")
    model = RecordingEmbedder()
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert BatchEmbedder(pool).batch_embed_with_pool(model, []) == []
    assert model.calls == []
