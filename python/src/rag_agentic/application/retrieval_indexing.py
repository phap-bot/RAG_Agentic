"""Shared retrieval indexing contracts ported from Go's retriever package.

This module currently covers the precomputed-vector path used by image
embeddings. It preserves row/vector alignment and routes rows only to stores
that serve vector retrieval.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Protocol


VECTOR_RETRIEVER_TYPE = "vector"


class EmbeddingModel(Protocol):
    def get_dimensions(self) -> int: ...


class IndexEngine(Protocol):
    def batch_index(
        self,
        embedder: PrecomputedEmbedder,
        rows: Sequence[dict[str, Any]],
        retriever_types: Sequence[str],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class EngineRegistration:
    engine: IndexEngine
    retriever_types: tuple[str, ...]


class CompositeVectorIndex:
    """Composite index adapter consumed by ``index_image_vector``."""

    def __init__(self, registrations: Sequence[EngineRegistration]):
        self.registrations = tuple(registrations)

    def batch_index_vectors(
        self,
        model: EmbeddingModel,
        rows: Sequence[dict[str, Any]],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        batch_index_precomputed_vectors(
            self.registrations, model, rows, vectors
        )


class PrecomputedEmbedder:
    """Embedder facade that returns vectors already aligned to index rows."""

    def __init__(self, model: EmbeddingModel, vectors: Sequence[Sequence[float]]):
        self.model = model
        self.vectors = [list(vector) for vector in vectors]

    def take(self, count: int) -> list[list[float]]:
        if count != len(self.vectors):
            raise ValueError(
                f"asked for {count} inputs, have {len(self.vectors)} vectors"
            )
        return self.vectors

    def embed(self, _text: str) -> list[float]:
        return self.take(1)[0]

    def batch_embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.take(len(texts))

    def batch_embed_with_pool(
        self, _model: EmbeddingModel, texts: Sequence[str]
    ) -> list[list[float]]:
        return self.batch_embed(texts)

    def window(self, start: int, end: int) -> PrecomputedEmbedder:
        """Create the exact vector slice paired with one index batch window."""
        return PrecomputedEmbedder(self.model, self.vectors[start:end])

    def get_dimensions(self) -> int:
        return self.model.get_dimensions()


def batch_index_precomputed_vectors(
    registrations: Sequence[EngineRegistration],
    model: EmbeddingModel,
    rows: Sequence[dict[str, Any]],
    vectors: Sequence[Sequence[float]],
) -> None:
    """Fan precomputed vectors out to registered vector retrieval engines.

    All validation happens before the first write. Engines run concurrently,
    and this function waits for every selected engine before propagating the
    first observed failure, matching the Go composite's lifecycle.
    """
    if len(rows) != len(vectors):
        raise ValueError(f"{len(vectors)} vectors for {len(rows)} index rows")

    seen: set[str] = set()
    for row in rows:
        source_id = row["source_id"]
        if source_id in seen:
            raise ValueError(f"source id {source_id} appears twice")
        seen.add(source_id)

    embedder = PrecomputedEmbedder(model, vectors)
    selected = [
        registration
        for registration in registrations
        if VECTOR_RETRIEVER_TYPE in registration.retriever_types
    ]
    if not selected:
        return

    first_error: Exception | None = None
    with ThreadPoolExecutor(max_workers=len(selected)) as executor:
        futures = [
            executor.submit(
                registration.engine.batch_index,
                embedder,
                rows,
                registration.retriever_types,
            )
            for registration in selected
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
    if first_error is not None:
        raise first_error
