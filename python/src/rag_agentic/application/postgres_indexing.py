"""PostgreSQL embedding writes and index metadata mutations.

Ports the storage contract in Go's PostgreSQL retriever repository. HNSW DDL
is intentionally delegated to a separately injected callback because index
creation must run concurrently outside a transaction and coordinate processes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from math import isfinite
from typing import Any, Protocol

from sqlalchemy import bindparam, text
from sqlalchemy.orm import Session, sessionmaker

VECTOR_RETRIEVER_TYPE = "vector"
_WRITE_BATCH_SIZE = 40
_EMBEDDING_WINDOW_SIZE = 200

_UPSERT_SQL = """INSERT INTO embeddings (
    source_id, source_type, chunk_id, knowledge_id, knowledge_base_id,
    tag_id, content, dimension, embedding, is_enabled
) VALUES (
    :source_id, :source_type, :chunk_id, :knowledge_id, :knowledge_base_id,
    :tag_id, :content, :dimension, CAST(:embedding AS halfvec), :is_enabled
)
ON CONFLICT (source_id, source_type) DO UPDATE SET
    chunk_id = EXCLUDED.chunk_id,
    knowledge_id = EXCLUDED.knowledge_id,
    knowledge_base_id = EXCLUDED.knowledge_base_id,
    tag_id = EXCLUDED.tag_id,
    content = EXCLUDED.content,
    dimension = EXCLUDED.dimension,
    embedding = EXCLUDED.embedding,
    is_enabled = EXCLUDED.is_enabled,
    updated_at = CURRENT_TIMESTAMP"""


class BatchEmbedder(Protocol):
    def batch_embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class PrecomputedVectorProvider(Protocol):
    def take(self, count: int) -> Sequence[Sequence[float]]: ...


class PostgresIndexRepository:
    """Write indexed chunks and maintain their searchable metadata."""

    def __init__(
        self,
        sessions: sessionmaker[Session],
        *,
        ensure_hnsw_index: Callable[[int], None] | None = None,
        batch_size: int = _WRITE_BATCH_SIZE,
        embedding_window_size: int = _EMBEDDING_WINDOW_SIZE,
    ) -> None:
        if batch_size <= 0 or embedding_window_size <= 0:
            raise ValueError("batch and embedding window sizes must be positive")
        self._sessions = sessions
        self._ensure_hnsw_index = ensure_hnsw_index
        self._batch_size = batch_size
        self._embedding_window_size = embedding_window_size

    @staticmethod
    def estimate_storage_size(
        rows: Sequence[Mapping[str, Any]], dimensions: int
    ) -> int:
        """Estimate Postgres content, halfvec, metadata, and HNSW bytes.

        Mirrors ``pgRepository.calculateIndexStorageSize``: UTF-8 content
        bytes + 200 bytes metadata + 6 bytes per dimension (2 for halfvec,
        approximately 4 for the HNSW index overhead).
        """
        if type(dimensions) is not int or dimensions < 0:
            raise ValueError("embedding dimensions must be a non-negative integer")
        metadata_bytes = 200
        vector_and_index_bytes = dimensions * 6
        return sum(
            len(_clean_text(row.get("content", "")).encode("utf-8"))
            + metadata_bytes
            + vector_and_index_bytes
            for row in rows
        )

    def batch_index(
        self,
        embedder: BatchEmbedder | PrecomputedVectorProvider,
        rows: Sequence[Mapping[str, Any]],
        retriever_types: Sequence[str],
    ) -> None:
        if not rows:
            return
        vector_enabled = VECTOR_RETRIEVER_TYPE in retriever_types
        is_precomputed = callable(getattr(embedder, "take", None))
        if vector_enabled and is_precomputed:
            precomputed = list(embedder.take(len(rows)))
            if len(precomputed) != len(rows):
                raise ValueError(
                    f"embedding model returned {len(precomputed)} vectors for {len(rows)} rows"
                )
            selected_rows = list(rows)
        elif vector_enabled:
            selected_rows = [
                row for row in rows if _clean_text(row.get("content", "")).strip()
            ]
            if not selected_rows:
                return
        else:
            selected_rows = list(rows)

        embed = getattr(embedder, "batch_embed", None) if vector_enabled else None
        for start in range(0, len(selected_rows), self._embedding_window_size):
            window = selected_rows[start : start + self._embedding_window_size]
            if is_precomputed and vector_enabled:
                vectors = precomputed[start : start + len(window)]
            elif vector_enabled:
                if not callable(embed):
                    raise TypeError("embedding model must provide batch_embed(texts)")
                contents = [_clean_text(row.get("content", "")) for row in window]
                vectors = list(embed(contents))
                if len(vectors) != len(window):
                    raise ValueError(
                        f"embedding model returned {len(vectors)} vectors for {len(window)} rows"
                    )
            else:
                vectors = [()] * len(window)

            values = [
                _index_values(row, vector if vector_enabled else ())
                for row, vector in zip(window, vectors, strict=True)
            ]
            self._save_values(values)

    def _save_values(self, values: Sequence[dict[str, object]]) -> None:
        # A single ON CONFLICT statement cannot affect the same source twice.
        # Keep the last value while preserving the first-seen key order.
        values = _deduplicate_rows(values)
        dimensions: set[int] = set()
        for start in range(0, len(values), self._batch_size):
            batch = values[start : start + self._batch_size]
            with self._sessions.begin() as session:
                session.execute(text(_UPSERT_SQL), batch)
            dimensions.update(row["dimension"] for row in batch if row["dimension"] > 0)
        if self._ensure_hnsw_index is not None:
            for dimension in dimensions:
                self._ensure_hnsw_index(dimension)

    def delete_by_chunk_id_list(self, chunk_ids: Sequence[str]) -> None:
        self._delete_ids("chunk_id", chunk_ids)

    def delete_by_source_id_list(self, source_ids: Sequence[str]) -> None:
        self._delete_ids("source_id", source_ids)

    def delete_by_knowledge_id_list(self, knowledge_ids: Sequence[str]) -> None:
        self._delete_ids("knowledge_id", knowledge_ids)

    def batch_update_chunk_enabled_status(self, status_by_chunk: Mapping[str, bool]) -> None:
        if not status_by_chunk:
            return
        grouped = {True: [], False: []}
        for chunk_id, enabled in status_by_chunk.items():
            if type(enabled) is not bool:
                raise ValueError("chunk enabled status must be boolean")
            grouped[enabled].append(chunk_id)
        with self._sessions.begin() as session:
            for enabled, chunk_ids in grouped.items():
                if chunk_ids:
                    session.execute(
                        text("UPDATE embeddings SET is_enabled = :enabled WHERE chunk_id IN :ids")
                        .bindparams(bindparam("ids", expanding=True)),
                        {"enabled": enabled, "ids": chunk_ids},
                    )

    def batch_update_chunk_tag_id(self, tag_by_chunk: Mapping[str, str]) -> None:
        if not tag_by_chunk:
            return
        grouped: dict[str, list[str]] = {}
        for chunk_id, tag_id in tag_by_chunk.items():
            if not isinstance(tag_id, str):
                raise ValueError("chunk tag ID must be a string")
            grouped.setdefault(tag_id, []).append(chunk_id)
        with self._sessions.begin() as session:
            for tag_id, chunk_ids in grouped.items():
                session.execute(
                    text("UPDATE embeddings SET tag_id = :tag_id WHERE chunk_id IN :ids")
                    .bindparams(bindparam("ids", expanding=True)),
                    {"tag_id": tag_id, "ids": chunk_ids},
                )

    def _delete_ids(self, column: str, ids: Sequence[str]) -> None:
        if not ids:
            return
        if column not in {"chunk_id", "source_id", "knowledge_id"}:
            raise ValueError("unsupported embedding identifier column")
        statement = text(f"DELETE FROM embeddings WHERE {column} IN :ids").bindparams(
            bindparam("ids", expanding=True)
        )
        with self._sessions.begin() as session:
            session.execute(statement, {"ids": tuple(ids)})


def _index_values(
    row: Mapping[str, Any], vector: Sequence[float]
) -> dict[str, object]:
    for field in (
        "source_id",
        "chunk_id",
        "knowledge_id",
        "knowledge_base_id",
        "tag_id",
        "content",
    ):
        value = row.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"index row {field} must be a string")
    source_type = row.get("source_type", 0)
    if type(source_type) is not int:
        raise ValueError("index row source_type must be an integer")
    is_enabled = row.get("is_enabled", False)
    if type(is_enabled) is not bool:
        raise ValueError("index row is_enabled must be boolean")
    values = {
        "source_id": str(row.get("source_id") or ""),
        "source_type": source_type,
        "chunk_id": str(row.get("chunk_id") or ""),
        "knowledge_id": str(row.get("knowledge_id") or ""),
        "knowledge_base_id": str(row.get("knowledge_base_id") or ""),
        "tag_id": str(row.get("tag_id") or ""),
        "content": _clean_text(row.get("content", "")),
        "dimension": len(vector),
        "embedding": _vector_literal(vector) if vector else None,
        "is_enabled": is_enabled,
    }
    return values


def _deduplicate_rows(rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    positions: dict[tuple[str, int], int] = {}
    result: list[dict[str, object]] = []
    for row in rows:
        key = (str(row["source_id"]), int(row["source_type"]))
        if key in positions:
            result[positions[key]] = row
        else:
            positions[key] = len(result)
            result.append(row)
    return result


def _clean_text(value: object) -> str:
    if value is None:
        return ""
    text_value = str(value)
    return text_value.encode("utf-8", errors="replace").decode("utf-8")


def _vector_literal(vector: Sequence[float]) -> str:
    values = []
    for value in vector:
        number = float(value)
        if not isfinite(number):
            raise ValueError("embedding values must be finite")
        values.append(format(number, ".9g"))
    return "[" + ",".join(values) + "]"


__all__ = ["PostgresIndexRepository"]
