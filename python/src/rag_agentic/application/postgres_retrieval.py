"""PostgreSQL pgvector and ParadeDB retrieval adapter.

Ports search behavior from
``internal/application/repository/retriever/postgres/repository.go``. The
application schema and extensions remain managed by the Go migrations; this
adapter uses parameterized SQL and the same ``embeddings`` table contract.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from math import isfinite
import logging
import time
from threading import Event, Lock
from collections.abc import Mapping
from typing import Callable, Sequence

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.knowledge_search_fanout import (
    GroupRetrieveOutcome,
    StoreGroupTimeoutError,
)
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_normalization import RetrieverResultBatch
from rag_agentic.application.knowledge_search_plan import (
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    RetrievalRequest,
)
from rag_agentic.application.postgres_indexing import PostgresIndexRepository
from rag_agentic.application.postgres_hnsw import PostgresHNSWIndexManager

logger = logging.getLogger(__name__)
POSTGRES_RETRIEVER_ENGINE_TYPE = "postgres"
_KEYWORD_SCORE_FUNCTION_SQL = """SELECT n.nspname || '.score' AS score_function
FROM pg_catalog.pg_proc p
JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace
WHERE n.nspname IN ('paradedb', 'pgsearch')
  AND p.proname = 'score' AND p.prokind = 'f' AND p.pronargs = 1
  AND p.proargtypes[0] = 'pg_catalog.anyelement'::regtype
  AND p.prorettype = 'pg_catalog.float4'::regtype
ORDER BY CASE n.nspname WHEN 'paradedb' THEN 0 ELSE 1 END
LIMIT 1"""


class PostgresRetrieveEngine:
    """Search the shared ``embeddings`` table using pgvector and ParadeDB."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        ensure_hnsw_index: Callable[[int], None] | None = None,
    ) -> None:
        self._sessions = sessions
        self._keyword_score_function = ""
        self._keyword_score_lock = Lock()
        self._hnsw_index_manager = (
            None
            if ensure_hnsw_index is not None
            else PostgresHNSWIndexManager.from_sessionmaker(sessions)
        )
        index_callback = ensure_hnsw_index or (
            self._hnsw_index_manager.ensure_index
            if self._hnsw_index_manager is not None
            else None
        )
        self._ensure_hnsw_index = index_callback
        self._index_repository = PostgresIndexRepository(
            sessions, ensure_hnsw_index=index_callback
        )

    def engine_type(self) -> str:
        return POSTGRES_RETRIEVER_ENGINE_TYPE

    def support(self) -> tuple[str, str]:
        return KEYWORD_RETRIEVER, VECTOR_RETRIEVER

    def batch_index(self, embedder, rows, retriever_types) -> None:
        self._index_repository.batch_index(embedder, rows, retriever_types)

    def delete_by_chunk_id_list(self, chunk_ids: Sequence[str]) -> None:
        self._index_repository.delete_by_chunk_id_list(chunk_ids)

    def delete_by_source_id_list(self, source_ids: Sequence[str]) -> None:
        self._index_repository.delete_by_source_id_list(source_ids)

    def delete_by_knowledge_id_list(self, knowledge_ids: Sequence[str]) -> None:
        self._index_repository.delete_by_knowledge_id_list(knowledge_ids)

    def batch_update_chunk_enabled_status(
        self, status_by_chunk: Mapping[str, bool]
    ) -> None:
        self._index_repository.batch_update_chunk_enabled_status(status_by_chunk)

    def batch_update_chunk_tag_id(self, tag_by_chunk: Mapping[str, str]) -> None:
        self._index_repository.batch_update_chunk_tag_id(tag_by_chunk)

    def retrieve(
        self,
        requests: Sequence[RetrievalRequest],
        *,
        timeout_seconds: float,
        cancellation_event: Event,
    ) -> GroupRetrieveOutcome:
        if not requests:
            return GroupRetrieveOutcome()
        if timeout_seconds <= 0:
            return GroupRetrieveOutcome(error=StoreGroupTimeoutError("PostgreSQL retrieval timed out"))

        deadline = time.monotonic() + timeout_seconds
        executor = ThreadPoolExecutor(
            max_workers=len(requests), thread_name_prefix="postgres-retrieval"
        )
        futures: list[Future[RetrieverResultBatch]] = [
            executor.submit(self._retrieve_one, request, deadline, cancellation_event)
            for request in requests
        ]
        results: list[RetrieverResultBatch] = []
        errors: list[Exception] = []
        try:
            for future in futures:
                if cancellation_event.is_set():
                    errors.append(InterruptedError("PostgreSQL retrieval cancelled"))
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    errors.append(StoreGroupTimeoutError("PostgreSQL retrieval timed out"))
                    break
                try:
                    results.append(future.result(timeout=remaining))
                except FutureTimeout:
                    errors.append(StoreGroupTimeoutError("PostgreSQL retrieval timed out"))
                    cancellation_event.set()
                    break
                except Exception as exc:
                    errors.append(exc)
        finally:
            if errors:
                cancellation_event.set()
            executor.shutdown(wait=False, cancel_futures=True)
        return GroupRetrieveOutcome(
            results=tuple(results), error=errors[0] if errors else None
        )

    def _retrieve_one(
        self,
        request: RetrievalRequest,
        deadline: float,
        cancellation_event: Event,
    ) -> RetrieverResultBatch:
        self._check_cancelled(cancellation_event, deadline)
        if request.retriever_type == VECTOR_RETRIEVER:
            hits = self._vector_retrieve(request, deadline, cancellation_event)
        elif request.retriever_type == KEYWORD_RETRIEVER:
            hits = self._keyword_retrieve(request, deadline, cancellation_event)
        else:
            raise ValueError(f"unsupported PostgreSQL retriever type: {request.retriever_type}")
        return RetrieverResultBatch(
            engine_type=POSTGRES_RETRIEVER_ENGINE_TYPE,
            retriever_type=request.retriever_type,
            hits=tuple(hits),
        )

    def _keyword_retrieve(
        self,
        request: RetrievalRequest,
        deadline: float,
        cancellation_event: Event,
    ) -> list[SearchIndexHit]:
        score_function = self._resolve_keyword_score_function(deadline, cancellation_event)
        filters = _retrieval_filters(request)
        statement = text(
            f"""SELECT id, content, source_id, source_type, chunk_id, knowledge_id,
       knowledge_base_id, tag_id, {score_function}(id) AS score
FROM embeddings
WHERE content ||| :query
  AND (is_enabled IS NULL OR is_enabled = TRUE)
  {_generated_question_filter(request.exclude_generated_question_kb_ids)}
  {_list_filter_sql(filters)}
ORDER BY score DESC
LIMIT :top_k"""
        )
        statement = _expanding_filters(statement, filters)
        with self._sessions.begin() as session:
            self._set_statement_timeout(session, deadline, cancellation_event)
            rows = session.execute(
                statement,
                filters | {"query": request.query, "top_k": max(0, request.top_k)},
            ).mappings().all()
        self._check_cancelled(cancellation_event, deadline)
        return [_row_to_hit(row, keyword=True) for row in rows]

    def _vector_retrieve(
        self,
        request: RetrievalRequest,
        deadline: float,
        cancellation_event: Event,
    ) -> list[SearchIndexHit]:
        dimension = len(request.embedding)
        if dimension == 0:
            return []
        if self._ensure_hnsw_index is not None:
            self._ensure_hnsw_index(dimension)
        if request.top_k <= 0:
            return []
        vector = _vector_literal(request.embedding)
        filters = _retrieval_filters(request)
        expanded_top_k = min(max(request.top_k * 2, 100), 200)
        expanded_top_k = max(expanded_top_k, request.top_k)
        ef_search = max(expanded_top_k, 40)
        statement = text(
            f"""SELECT id, content, source_id, source_type, chunk_id, knowledge_id,
       knowledge_base_id, tag_id, 1 - distance AS score
FROM (
    SELECT id, content, source_id, source_type, chunk_id, knowledge_id,
           knowledge_base_id, tag_id,
           embedding::halfvec({dimension}) <=> CAST(:query_vector AS halfvec({dimension})) AS distance
    FROM embeddings
    WHERE dimension = :dimension
      AND (is_enabled IS NULL OR is_enabled = TRUE)
      {_list_filter_sql(filters)}
      {_generated_question_filter(request.exclude_generated_question_kb_ids)}
    ORDER BY embedding::halfvec({dimension}) <=> CAST(:query_vector AS halfvec({dimension}))
    LIMIT :candidate_limit
) AS candidates
WHERE distance <= :max_distance
ORDER BY distance ASC
LIMIT :top_k"""
        )
        statement = _expanding_filters(statement, filters)
        parameters = filters | {
            "query_vector": vector,
            "dimension": dimension,
            "candidate_limit": expanded_top_k,
            "max_distance": 1.0 - request.threshold,
            "top_k": request.top_k,
        }
        rows = self._run_vector_query(
            statement,
            parameters,
            ef_search,
            deadline,
            cancellation_event,
        )
        return [_row_to_hit(row, keyword=False) for row in rows[: request.top_k]]

    def _run_vector_query(
        self,
        statement,
        parameters: dict[str, object],
        ef_search: int,
        deadline: float,
        cancellation_event: Event,
    ):
        try:
            with self._sessions.begin() as session:
                self._set_statement_timeout(session, deadline, cancellation_event)
                try:
                    session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_search}"))
                except Exception as exc:
                    if "hnsw.ef_search" not in str(exc):
                        raise
                    raise _UnsupportedHNSWSetting from exc
                try:
                    session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
                except Exception as exc:
                    if "hnsw.iterative_scan" not in str(exc):
                        raise
                    raise _UnsupportedHNSWSetting from exc
                return session.execute(statement, parameters).mappings().all()
        except _UnsupportedHNSWSetting:
            self._check_cancelled(cancellation_event, deadline)
            with self._sessions.begin() as session:
                self._set_statement_timeout(session, deadline, cancellation_event)
                return session.execute(statement, parameters).mappings().all()

    def _resolve_keyword_score_function(
        self, deadline: float, cancellation_event: Event
    ) -> str:
        if self._keyword_score_function:
            return self._keyword_score_function
        with self._keyword_score_lock:
            if self._keyword_score_function:
                return self._keyword_score_function
            self._check_cancelled(cancellation_event, deadline)
            with self._sessions.begin() as session:
                self._set_statement_timeout(session, deadline, cancellation_event)
                row = session.execute(text(_KEYWORD_SCORE_FUNCTION_SQL)).mappings().first()
            score_function = row["score_function"] if row else None
            if score_function not in {"paradedb.score", "pgsearch.score"}:
                raise RuntimeError(
                    "PostgreSQL keyword retrieval requires paradedb.score(anyelement) "
                    "or pgsearch.score(anyelement); check pg_search extension compatibility"
                )
            self._keyword_score_function = score_function
            return score_function

    @staticmethod
    def _set_statement_timeout(session, deadline: float, cancellation_event: Event) -> None:
        PostgresRetrieveEngine._check_cancelled(cancellation_event, deadline)
        timeout_ms = max(1, int((deadline - time.monotonic()) * 1000))
        session.execute(
            text("SELECT set_config('statement_timeout', :timeout, true)"),
            {"timeout": f"{timeout_ms}ms"},
        )

    @staticmethod
    def _check_cancelled(cancellation_event: Event, deadline: float) -> None:
        if cancellation_event.is_set():
            raise InterruptedError("PostgreSQL retrieval cancelled")
        if time.monotonic() >= deadline:
            raise StoreGroupTimeoutError("PostgreSQL retrieval timed out")


class _UnsupportedHNSWSetting(RuntimeError):
    """The server rejected an optional pgvector setting; retry without it."""


def _retrieval_filters(request: RetrievalRequest) -> dict[str, tuple[str, ...]]:
    return {
        "knowledge_base_ids": request.knowledge_base_ids,
        "knowledge_ids": request.knowledge_ids,
        "tag_ids": request.tag_ids,
        "exclude_generated_question_kb_ids": request.exclude_generated_question_kb_ids,
    }


def _list_filter_sql(filters: dict[str, tuple[str, ...]]) -> str:
    names = {
        "knowledge_base_ids": "knowledge_base_id",
        "knowledge_ids": "knowledge_id",
        "tag_ids": "tag_id",
    }
    return "\n  ".join(
        f"AND {names[name]} IN :{name}"
        for name, values in filters.items()
        if values and name in names
    )


def _expanding_filters(statement, filters: dict[str, tuple[str, ...]]):
    for name, values in filters.items():
        if values:
            statement = statement.bindparams(bindparam(name, expanding=True))
    excluded = filters.get("exclude_generated_question_kb_ids", ())
    if excluded:
        statement = statement.bindparams(
            bindparam("exclude_generated_question_kb_ids", expanding=True)
        )
    return statement


def _generated_question_filter(knowledge_base_ids: Sequence[str]) -> str:
    if not knowledge_base_ids:
        return ""
    return """AND NOT (
      knowledge_base_id IN :exclude_generated_question_kb_ids
      AND source_type = 0
      AND chunk_id <> ''
      AND starts_with(source_id, chunk_id || '-')
    )"""


def _vector_literal(vector: Sequence[float]) -> str:
    values = []
    for value in vector:
        number = float(value)
        if not isfinite(number):
            raise ValueError("query embedding values must be finite")
        values.append(format(number, ".9g"))
    return "[" + ",".join(values) + "]"


def _row_to_hit(row, *, keyword: bool) -> SearchIndexHit:
    score = float(row["score"] or 0.0)
    return SearchIndexHit(
        chunk_id=str(row["chunk_id"] or ""),
        knowledge_id=str(row["knowledge_id"] or ""),
        knowledge_base_id=str(row["knowledge_base_id"] or ""),
        score=score,
        vector_score=0.0 if keyword else score,
        match_type=1 if keyword else 0,
        content=str(row["content"] or ""),
        source_type=int(row["source_type"] or 0),
    )


__all__ = ["POSTGRES_RETRIEVER_ENGINE_TYPE", "PostgresRetrieveEngine"]
