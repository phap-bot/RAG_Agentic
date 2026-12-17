"""Background lifecycle for PostgreSQL halfvec HNSW indexes.

The manager mirrors the Go retriever's lazy, best-effort index creation. Index
DDL runs on an autocommit connection because PostgreSQL requires
``CREATE/DROP INDEX CONCURRENTLY`` to run outside a transaction.
"""

from __future__ import annotations

import logging
import os
from threading import Lock, Thread

from sqlalchemy import Engine, text
from sqlalchemy.orm import sessionmaker

logger = logging.getLogger(__name__)

MAX_HNSW_HALFVEC_DIMENSION = 4000
_ADVISORY_LOCK_KEY = 0x574B4E48

_FIND_DIMENSION_INDEXES = text(
    """SELECT n.nspname AS schema_name, c.relname AS index_name,
       i.indisvalid AS valid
FROM pg_index AS i
JOIN pg_class AS c ON c.oid = i.indexrelid
JOIN pg_namespace AS n ON n.oid = c.relnamespace
WHERE i.indrelid = 'embeddings'::regclass
  AND pg_get_indexdef(i.indexrelid) LIKE '%USING hnsw%'
  AND pg_get_indexdef(i.indexrelid) LIKE :dimension_pattern
  AND pg_get_indexdef(i.indexrelid) LIKE '%halfvec_cosine_ops%'
  AND (i.indpred IS NULL OR pg_get_expr(i.indpred, i.indrelid) = :predicate)"""
)


class PostgresHNSWIndexManager:
    """Schedule at most one non-blocking index check per dimension per process."""

    def __init__(self, engine: Engine, *, auto_index: bool | None = None) -> None:
        self._engine = engine
        self._auto_index = (
            os.getenv("AUTO_MIGRATE") != "false" if auto_index is None else auto_index
        )
        self._seen_dimensions: set[int] = set()
        self._lock = Lock()

    @classmethod
    def from_sessionmaker(
        cls, sessions: sessionmaker, *, auto_index: bool | None = None
    ) -> PostgresHNSWIndexManager | None:
        """Build from SQLAlchemy's bound session factory when one is available."""
        engine = getattr(sessions, "kw", {}).get("bind")
        if engine is None or not hasattr(engine, "connect"):
            return None
        return cls(engine, auto_index=auto_index)

    def ensure_index(self, dimension: int) -> None:
        if dimension <= 0 or not self._auto_index:
            return
        with self._lock:
            if dimension in self._seen_dimensions:
                return
            self._seen_dimensions.add(dimension)
        Thread(
            target=self._build_in_background,
            args=(dimension,),
            name=f"postgres-hnsw-{dimension}",
            daemon=True,
        ).start()

    def create_index(self, dimension: int) -> None:
        """Ensure one full-coverage partial HNSW index, without blocking callers."""
        if dimension <= 0:
            return
        if dimension > MAX_HNSW_HALFVEC_DIMENSION:
            logger.warning(
                "No HNSW index for %d-dim embeddings: pgvector halfvec indexes "
                "support at most %d dimensions; vector queries will scan sequentially",
                dimension,
                MAX_HNSW_HALFVEC_DIMENSION,
            )
            return

        index_name = f"embeddings_embedding_idx_{dimension}"
        predicate = f"(dimension = {dimension})"
        with self._engine.connect() as raw_connection:
            connection = raw_connection.execution_options(isolation_level="AUTOCOMMIT")
            self._build_on_connection(
                connection, dimension, index_name, predicate
            )

    def _build_on_connection(self, connection, dimension, index_name, predicate) -> None:
        locked = connection.execute(
            text("SELECT pg_try_advisory_lock(:lock_key, :dimension)"),
            {"lock_key": _ADVISORY_LOCK_KEY, "dimension": dimension},
        ).scalar_one()
        if not locked:
            logger.info(
                "Another process is building the HNSW index for %d-dim embeddings",
                dimension,
            )
            return

        try:
            self._build_locked(connection, dimension, index_name, predicate)
        finally:
            try:
                connection.execute(
                    text("SELECT pg_advisory_unlock(:lock_key, :dimension)"),
                    {"lock_key": _ADVISORY_LOCK_KEY, "dimension": dimension},
                )
            except Exception:
                logger.warning("Could not release PostgreSQL HNSW advisory lock", exc_info=True)

    def _build_locked(self, connection, dimension, index_name, predicate) -> None:
        parameters = {
            "dimension_pattern": f"%halfvec({dimension})%",
            "predicate": predicate,
        }
        rows = connection.execute(_FIND_DIMENSION_INDEXES, parameters).mappings().all()
        if any(row["valid"] for row in rows):
            logger.debug("A valid HNSW index already covers %d dimensions", dimension)
            return

        connection.execute(text("SET statement_timeout = 0"))
        try:
            for row in rows:
                qualified_name = _quote_qualified_name(
                    connection, row["schema_name"], row["index_name"]
                )
                if row["index_name"] != index_name:
                    logger.warning(
                        "Invalid HNSW index %s covers %d-dim embeddings; leaving it untouched",
                        qualified_name,
                        dimension,
                    )
                    continue

                in_flight = connection.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_progress_create_index "
                        "WHERE relid = 'embeddings'::regclass"
                    )
                ).scalar_one()
                if in_flight:
                    logger.info("HNSW index %s is still being built", qualified_name)
                    return

                logger.warning("Dropping invalid HNSW index %s before rebuilding", qualified_name)
                connection.execute(text(f"DROP INDEX CONCURRENTLY IF EXISTS {qualified_name}"))

            logger.info(
                "Building HNSW index %s for %d-dim embeddings concurrently",
                index_name,
                dimension,
            )
            connection.execute(
                text(
                    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {index_name} "
                    "ON embeddings USING hnsw "
                    f"((embedding::halfvec({dimension})) halfvec_cosine_ops) "
                    f"WITH (m = 16, ef_construction = 64) WHERE (dimension = {dimension})"
                )
            )

            verified = connection.execute(
                text(
                    """SELECT indisvalid
  AND pg_get_indexdef(indexrelid) LIKE :dimension_pattern
  AND pg_get_indexdef(indexrelid) LIKE '%USING hnsw%'
  AND pg_get_indexdef(indexrelid) LIKE '%halfvec_cosine_ops%'
  AND (indpred IS NULL OR pg_get_expr(indpred, indrelid) = :predicate)
FROM pg_index
WHERE indexrelid = to_regclass(:index_name)
  AND indrelid = 'embeddings'::regclass"""
                ),
                {
                    "dimension_pattern": f"%halfvec({dimension})%",
                    "predicate": f"(dimension = {dimension})",
                    "index_name": index_name,
                },
            ).scalar_one_or_none()
            if verified is not True:
                raise RuntimeError(
                    f"{index_name} is missing or invalid for full {dimension}-dim coverage"
                )
            logger.info("HNSW index %s for %d dimensions is ready", index_name, dimension)
        finally:
            try:
                connection.execute(text("RESET statement_timeout"))
            except Exception:
                logger.warning(
                    "Could not reset statement_timeout after HNSW index creation; "
                    "the pooled connection may retain the override",
                    exc_info=True,
                )

    def _build_in_background(self, dimension: int) -> None:
        try:
            self.create_index(dimension)
        except Exception:
            logger.warning(
                "HNSW index creation failed for %d-dim embeddings; vector queries may "
                "scan sequentially. Build it manually with CREATE INDEX CONCURRENTLY "
                "or restart the process to retry",
                dimension,
                exc_info=True,
            )


def _quote_qualified_name(connection, schema_name: str, index_name: str) -> str:
    preparer = connection.dialect.identifier_preparer
    return f"{preparer.quote_schema(schema_name)}.{preparer.quote(index_name)}"


__all__ = ["MAX_HNSW_HALFVEC_DIMENSION", "PostgresHNSWIndexManager"]
