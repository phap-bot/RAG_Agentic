from contextlib import contextmanager

import pytest

from rag_agentic.application.postgres_indexing import PostgresIndexRepository


class FakeSession:
    def __init__(self, calls):
        self.calls = calls

    def execute(self, statement, parameters=None):
        self.calls.append((str(statement), parameters))


class FakeSessionFactory:
    def __init__(self):
        self.calls = []

    @contextmanager
    def begin(self):
        yield FakeSession(self.calls)


class BatchEmbedder:
    def __init__(self, vectors):
        self.vectors = vectors
        self.inputs = []

    def batch_embed(self, texts):
        start = sum(len(previous) for previous in self.inputs)
        self.inputs.append(tuple(texts))
        return self.vectors[start : start + len(texts)]


class PrecomputedVectors:
    def __init__(self, vectors):
        self.vectors = vectors
        self.counts = []

    def take(self, count):
        self.counts.append(count)
        return self.vectors


def row(source_id, **values):
    return {
        "source_id": source_id,
        "source_type": 0,
        "chunk_id": source_id,
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "content": source_id,
        "is_enabled": True,
    } | values


def test_batch_index_filters_blank_text_and_upserts_last_duplicate():
    sessions = FakeSessionFactory()
    embedder = BatchEmbedder([(0.1, 0.2), (0.3, 0.4)])
    repository = PostgresIndexRepository(sessions)

    repository.batch_index(
        embedder,
        [
            row("duplicate", content="first"),
            row("blank", content=" \t "),
            row("duplicate", content="last", tag_id="tag-2"),
        ],
        ("vector",),
    )

    assert embedder.inputs == [("first", "last")]
    assert len(sessions.calls) == 1
    sql, parameters = sessions.calls[0]
    assert "ON CONFLICT (source_id, source_type) DO UPDATE SET" in sql
    assert "embedding = EXCLUDED.embedding" in sql
    assert len(parameters) == 1
    assert parameters[0]["source_id"] == "duplicate"
    assert parameters[0]["content"] == "last"
    assert parameters[0]["tag_id"] == "tag-2"
    assert parameters[0]["dimension"] == 2
    assert parameters[0]["embedding"] == "[0.3,0.4]"


def test_precomputed_vectors_keep_original_row_alignment_including_blank_content():
    sessions = FakeSessionFactory()
    vectors = PrecomputedVectors([(1.0,), (2.0,)])
    repository = PostgresIndexRepository(sessions)

    repository.batch_index(
        vectors,
        [row("image-1", content=""), row("image-2", content="caption")],
        ("vector",),
    )

    assert vectors.counts == [2]
    _, parameters = sessions.calls[0]
    assert [item["embedding"] for item in parameters] == ["[1]", "[2]"]


def test_keyword_only_index_writes_metadata_without_embedding():
    sessions = FakeSessionFactory()
    repository = PostgresIndexRepository(sessions)

    repository.batch_index(None, [row("keyword", content="text")], ("keywords",))

    _, parameters = sessions.calls[0]
    assert parameters[0]["dimension"] == 0
    assert parameters[0]["embedding"] is None


def test_vector_batches_schedule_each_dimension_once_after_successful_writes():
    sessions = FakeSessionFactory()
    scheduled = []
    repository = PostgresIndexRepository(
        sessions,
        ensure_hnsw_index=scheduled.append,
        batch_size=1,
    )
    embedder = BatchEmbedder([(0.1,), (0.2, 0.3)])

    repository.batch_index(
        embedder, [row("one"), row("two")], ("vector",)
    )

    assert len(sessions.calls) == 2
    assert scheduled == [1, 2]


def test_large_embedding_writes_are_bounded_to_two_hundred_texts_per_window():
    sessions = FakeSessionFactory()
    embedder = BatchEmbedder([(0.25,) for _ in range(201)])
    repository = PostgresIndexRepository(sessions)
    rows = [row(f"chunk-{index}") for index in range(201)]

    repository.batch_index(embedder, rows, ("vector",))

    assert [len(window) for window in embedder.inputs] == [200, 1]
    assert len(sessions.calls) == 6


def test_index_row_contract_rejects_non_boolean_enabled_state():
    sessions = FakeSessionFactory()
    repository = PostgresIndexRepository(sessions)

    with pytest.raises(ValueError, match="is_enabled must be boolean"):
        repository.batch_index(None, [row("bad", is_enabled="false")], ("keywords",))
    assert sessions.calls == []


def test_delete_and_metadata_updates_are_parameterized_and_empty_inputs_are_noops():
    sessions = FakeSessionFactory()
    repository = PostgresIndexRepository(sessions)

    repository.delete_by_chunk_id_list([])
    repository.delete_by_source_id_list(["source-1", "source-2"])
    repository.batch_update_chunk_enabled_status({"chunk-1": True, "chunk-2": False})
    repository.batch_update_chunk_tag_id({"chunk-1": "tag-a", "chunk-2": "tag-b"})

    assert len(sessions.calls) == 5
    assert "DELETE FROM embeddings WHERE source_id IN" in sessions.calls[0][0]
    status_updates = [call for call in sessions.calls if "SET is_enabled" in call[0]]
    assert {call[1]["enabled"] for call in status_updates} == {True, False}
    tag_updates = [call for call in sessions.calls if "SET tag_id" in call[0]]
    assert len(tag_updates) == 2


def test_non_finite_embedding_is_rejected_before_any_database_write():
    sessions = FakeSessionFactory()
    repository = PostgresIndexRepository(sessions)
    embedder = BatchEmbedder([(float("nan"),)])

    with pytest.raises(ValueError, match="must be finite"):
        repository.batch_index(embedder, [row("bad")], ("vector",))
    assert sessions.calls == []


def test_storage_estimate_matches_utf8_content_halfvec_and_hnsw_contract():
    rows = [row("ascii", content="abc"), row("unicode", content="中文")]

    assert PostgresIndexRepository.estimate_storage_size(rows, 3) == (
        3 + 200 + 18 + 6 + 200 + 18
    )


@pytest.mark.parametrize("dimensions", [-1, True, 1.5])
def test_storage_estimate_rejects_invalid_dimensions(dimensions):
    with pytest.raises(ValueError, match="non-negative integer"):
        PostgresIndexRepository.estimate_storage_size([row("one")], dimensions)
