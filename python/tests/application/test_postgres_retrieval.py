from contextlib import contextmanager
from threading import Event

import pytest

from rag_agentic.application.knowledge_search_plan import RetrievalRequest
from rag_agentic.application.postgres_retrieval import PostgresRetrieveEngine


def hit_row(**changes):
    return {
        "id": 1,
        "content": "result body",
        "source_id": "chunk-1",
        "source_type": 0,
        "chunk_id": "chunk-1",
        "knowledge_id": "knowledge-1",
        "knowledge_base_id": "kb-1",
        "tag_id": "tag-1",
        "score": 0.87,
    } | changes


class FakeResult:
    def __init__(self, rows=()):
        self._rows = list(rows)

    def mappings(self):
        return self

    def all(self):
        return self._rows

    def first(self):
        return self._rows[0] if self._rows else None


class FakeSession:
    def __init__(self, factory):
        self.factory = factory

    def execute(self, statement, parameters=None):
        sql = str(statement)
        self.factory.calls.append((sql, parameters or {}))
        if "pg_catalog.pg_proc" in sql:
            return FakeResult([{"score_function": self.factory.score_function}])
        if "SET LOCAL hnsw.ef_search" in sql and self.factory.reject_ef_search:
            raise RuntimeError("unrecognized configuration parameter hnsw.ef_search")
        if "SET LOCAL hnsw.iterative_scan" in sql and self.factory.reject_iterative_scan:
            raise RuntimeError("unrecognized configuration parameter hnsw.iterative_scan")
        if "FROM embeddings" in sql:
            if self.factory.query_error is not None:
                raise self.factory.query_error
            return FakeResult(self.factory.rows)
        return FakeResult()


class FakeSessionFactory:
    def __init__(
        self,
        rows=(),
        *,
        score_function="paradedb.score",
        reject_ef_search=False,
        reject_iterative_scan=False,
        query_error=None,
    ):
        self.rows = list(rows)
        self.score_function = score_function
        self.reject_ef_search = reject_ef_search
        self.reject_iterative_scan = reject_iterative_scan
        self.query_error = query_error
        self.calls = []

    @contextmanager
    def __call__(self):
        yield FakeSession(self)

    @contextmanager
    def begin(self):
        yield FakeSession(self)


def test_vector_query_preserves_hnsw_expression_filters_and_similarity_threshold():
    sessions = FakeSessionFactory([hit_row()])
    engine = PostgresRetrieveEngine(sessions)
    request = RetrievalRequest(
        "query",
        ("kb-1", "kb-2"),
        30,
        0.75,
        "vector",
        knowledge_ids=("knowledge-1",),
        tag_ids=("tag-1",),
        embedding=(0.1, 0.2, 0.3),
        exclude_generated_question_kb_ids=("kb-2",),
    )

    outcome = engine.retrieve(
        (request,), timeout_seconds=2, cancellation_event=Event()
    )

    assert outcome.error is None
    batch = outcome.results[0]
    assert batch.engine_type == "postgres"
    assert batch.retriever_type == "vector"
    assert batch.hits[0].vector_score == 0.87
    query, params = next(
        (sql, params) for sql, params in sessions.calls if "FROM embeddings" in sql
    )
    assert "embedding::halfvec(3) <=> CAST(:query_vector AS halfvec(3))" in query
    assert "AND knowledge_base_id IN (" in query
    assert "AND knowledge_id IN (" in query
    assert "AND tag_id IN (" in query
    assert "starts_with(source_id, chunk_id || '-')" in query
    assert params["query_vector"] == "[0.1,0.2,0.3]"
    assert params["candidate_limit"] == 100
    assert params["max_distance"] == pytest.approx(0.25)
    assert params["top_k"] == 30


def test_old_pgvector_setting_falls_back_to_query_without_guc_override():
    sessions = FakeSessionFactory([hit_row()], reject_iterative_scan=True)
    engine = PostgresRetrieveEngine(sessions)
    request = RetrievalRequest("q", ("kb-1",), 10, 0.0, "vector", embedding=(1.0,))

    result = engine.retrieve(
        (request,), timeout_seconds=2, cancellation_event=Event()
    )

    assert result.error is None
    assert sum("FROM embeddings" in sql for sql, _ in sessions.calls) == 1
    assert any("SET LOCAL hnsw.iterative_scan" in sql for sql, _ in sessions.calls)


def test_keyword_query_probes_and_caches_supported_score_function():
    sessions = FakeSessionFactory([hit_row()], score_function="pgsearch.score")
    engine = PostgresRetrieveEngine(sessions)
    request = RetrievalRequest(
        "needle",
        ("kb-1",),
        5,
        0.0,
        "keywords",
        knowledge_ids=("knowledge-1",),
        exclude_generated_question_kb_ids=("kb-1",),
    )

    first = engine.retrieve((request,), timeout_seconds=2, cancellation_event=Event())
    second = engine.retrieve((request,), timeout_seconds=2, cancellation_event=Event())

    assert first.error is None and second.error is None
    assert first.results[0].hits[0].match_type == 1
    assert first.results[0].hits[0].vector_score == 0
    assert sum("pg_catalog.pg_proc" in sql for sql, _ in sessions.calls) == 1
    keyword_sql = next(sql for sql, _ in sessions.calls if "FROM embeddings" in sql)
    assert "pgsearch.score(id) AS score" in keyword_sql
    assert "content ||| :query" in keyword_sql


def test_keyword_retrieval_rejects_unavailable_score_functions():
    sessions = FakeSessionFactory([], score_function="custom.score")
    engine = PostgresRetrieveEngine(sessions)
    request = RetrievalRequest("q", (), 5, 0.0, "keywords")

    outcome = engine.retrieve(
        (request,), timeout_seconds=2, cancellation_event=Event()
    )

    assert outcome.results == ()
    assert "requires paradedb.score" in str(outcome.error)


def test_non_finite_embedding_values_are_rejected_before_query():
    sessions = FakeSessionFactory()
    engine = PostgresRetrieveEngine(sessions)
    request = RetrievalRequest("q", (), 5, 0.0, "vector", embedding=(float("nan"),))

    outcome = engine.retrieve(
        (request,), timeout_seconds=2, cancellation_event=Event()
    )

    assert "must be finite" in str(outcome.error)
    assert not any("FROM embeddings" in sql for sql, _ in sessions.calls)
