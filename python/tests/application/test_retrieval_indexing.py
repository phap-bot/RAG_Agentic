import pytest

from rag_agentic.application.retrieval_indexing import (
    CompositeVectorIndex,
    EngineRegistration,
    PrecomputedEmbedder,
    batch_index_precomputed_vectors,
)


class TextModel:
    def embed(self, text):
        raise AssertionError("precomputed image vectors must not call the text model")

    def batch_embed(self, texts):
        raise AssertionError("precomputed image vectors must not call the text model")

    def get_dimensions(self):
        return 2


class RecordingEngine:
    def __init__(self, error=None):
        self.error = error
        self.rows = []
        self.vectors = []

    def batch_index(self, embedder, rows, retriever_types):
        if self.error:
            raise self.error
        values = embedder.batch_embed_with_pool(
            TextModel(), [row["content"] for row in rows]
        )
        self.rows.extend(rows)
        self.vectors.extend(values)


def _row(source_id, content=None):
    return {
        "source_id": source_id,
        "content": content or source_id,
        "source_type": 3,
    }


def test_uses_given_vectors_and_only_indexes_vector_retrievers():
    keyword = RecordingEngine()
    vector = RecordingEngine()
    rows = [_row("a", "red bicycle"), _row("b", "blue car")]
    vectors = [[0.1, 0.2], [0.3, 0.4]]

    batch_index_precomputed_vectors(
        [
            EngineRegistration(keyword, ("keywords",)),
            EngineRegistration(vector, ("keywords", "vector")),
        ],
        TextModel(), rows, vectors,
    )

    assert keyword.rows == []
    assert vector.rows == rows
    assert vector.vectors == vectors


def test_refuses_vector_count_mismatch_and_duplicate_source_ids_before_writes():
    engine = RecordingEngine()
    registration = [EngineRegistration(engine, ("vector",))]

    with pytest.raises(ValueError, match="2 vectors for 1 index rows"):
        batch_index_precomputed_vectors(registration, TextModel(), [_row("a")], [[1], [2]])
    with pytest.raises(ValueError, match="source id a appears twice"):
        batch_index_precomputed_vectors(
            registration, TextModel(), [_row("a"), _row("a")], [[1], [2]]
        )
    assert engine.rows == []


def test_precomputed_adapter_checks_exact_batch_size_and_keeps_window_order():
    vectors = [[float(index)] for index in range(437)]
    embedder = PrecomputedEmbedder(TextModel(), vectors)

    assert PrecomputedEmbedder(TextModel(), vectors[:1]).embed("ignored") == [0.0]
    assert embedder.window(200, 400).batch_embed(["x"] * 200) == vectors[200:400]
    with pytest.raises(ValueError, match="asked for 3 inputs, have 2 vectors"):
        embedder.window(0, 2).batch_embed(["a", "b", "c"])


def test_waits_for_all_vector_engines_and_propagates_engine_failure():
    good = RecordingEngine()
    bad = RecordingEngine(ConnectionError("vector store unavailable"))

    with pytest.raises(ConnectionError, match="vector store unavailable"):
        batch_index_precomputed_vectors(
            [EngineRegistration(good, ("vector",)), EngineRegistration(bad, ("vector",))],
            TextModel(), [_row("a")], [[0.1, 0.2]],
        )
    assert good.rows == [_row("a")]


def test_composite_vector_index_implements_image_indexing_boundary():
    engine = RecordingEngine()
    composite = CompositeVectorIndex([EngineRegistration(engine, ("vector",))])

    composite.batch_index_vectors(TextModel(), [_row("image")], [[0.1, 0.2]])

    assert engine.vectors == [[0.1, 0.2]]
