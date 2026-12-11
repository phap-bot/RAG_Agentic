"""Image vector chunk persistence and precomputed-vector indexing.

Ported from ``ImageMultimodalService.indexImageVector``. Repository and
retrieval-engine implementations are injected so this application behavior
can be used by a Python worker without coupling it to a specific backend.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.models.embedding_contracts import EmbeddingImage, ImageInputLimits
from rag_agentic.models.imageprep import prepare_embedding_image


IMAGE_SOURCE_TYPE = 3
TEXT_CHUNK_SOURCE_TYPE = 0
CHUNK_STATUS_INDEXED = 2


class ImageEmbeddingModel(Protocol):
    def accepts_images(self) -> bool: ...

    def image_limits(self) -> ImageInputLimits: ...

    def batch_embed_images(self, images: list[EmbeddingImage]) -> list[list[float]]: ...

    def get_dimensions(self) -> int: ...


class ImageChunkRepository(Protocol):
    def create_chunks(self, chunks: list[dict[str, Any]]) -> None: ...

    def get_chunk_by_id_only(self, chunk_id: str) -> Mapping[str, Any]: ...

    def update_chunk(self, chunk: dict[str, Any]) -> None: ...


class PrecomputedVectorIndex(Protocol):
    def batch_index_vectors(
        self,
        model: ImageEmbeddingModel,
        rows: list[dict[str, Any]],
        vectors: list[list[float]],
    ) -> None: ...


class TextChunkIndex(Protocol):
    def batch_index(
        self, model: Any, rows: list[dict[str, Any]]
    ) -> None: ...


def index_image_chunks(
    *,
    chunks: Sequence[Mapping[str, Any]],
    needs_embedding_model: bool,
    repository: ImageChunkRepository,
    embedding_model: Any | None,
    text_index: TextChunkIndex | None,
) -> bool:
    """Index OCR/caption chunks as normal text sources and persist their status.

    KBs with no embedding-backed pipeline still mark stored multimodal chunks
    as indexed, matching the Wiki-only KB path. Repository status failures are
    best-effort; an indexing failure leaves every chunk in its stored state.
    """
    if needs_embedding_model:
        if embedding_model is None or text_index is None:
            return False
        rows = [
            {
                "content": chunk["content"],
                "source_id": chunk["id"],
                "source_type": TEXT_CHUNK_SOURCE_TYPE,
                "chunk_id": chunk["id"],
                "knowledge_id": chunk["knowledge_id"],
                "knowledge_base_id": chunk["knowledge_base_id"],
                "is_enabled": bool(chunk.get("is_enabled", False)),
            }
            for chunk in chunks
        ]
        try:
            text_index.batch_index(embedding_model, rows)
        except Exception:
            return False

    for chunk in chunks:
        try:
            stored_chunk = dict(repository.get_chunk_by_id_only(chunk["id"]))
            stored_chunk["status"] = CHUNK_STATUS_INDEXED
            repository.update_chunk(stored_chunk)
        except Exception:
            continue
    return needs_embedding_model


def index_image_vector(
    *,
    knowledge_base: Mapping[str, Any],
    payload: Mapping[str, Any],
    image_bytes: bytes,
    chunks: Sequence[Mapping[str, Any]],
    model: ImageEmbeddingModel,
    repository: ImageChunkRepository,
    vector_index: PrecomputedVectorIndex,
    id_factory: Callable[[], str] | None = None,
    now: datetime | None = None,
) -> str:
    """Embed, persist, and index one image vector; failures remain best-effort.

    The KB default applies when the queued payload has no explicit choice.
    An explicit true still requires vector search to be enabled on the KB.
    The OCR/caption text chunk is indexed separately; failure here only loses
    image-level recall and therefore returns a trace status instead of raising.
    """
    vector_enabled = bool(knowledge_base.get("vector_enabled", False))
    configured_enabled = bool(knowledge_base.get("image_vector_enabled", False))
    override = payload.get("image_vector_enabled")
    enabled = vector_enabled and (configured_enabled if override is None else bool(override))
    if not enabled or not model.accepts_images():
        return ""
    if payload.get("image_source_type") == "scanned_pdf":
        return "skipped: scanned page"

    source = None
    for chunk in chunks:
        chunk_type = chunk.get("chunk_type")
        if chunk_type == "image_caption":
            source = chunk
            break
        if chunk_type == "image_ocr":
            source = chunk
    if source is None:
        return "skipped: no caption or OCR text"

    try:
        prepared = prepare_embedding_image(image_bytes, model.image_limits())
    except Exception as exc:
        return f"failed: {exc}"
    try:
        vectors = model.batch_embed_images([prepared])
    except Exception as exc:
        return f"failed: {exc}"

    # The embedding adapter guarantees one output for the one requested image.
    image_vector = vectors[0]
    dimensions = model.get_dimensions()
    if dimensions > 0 and len(image_vector) != dimensions:
        return f"failed: {len(image_vector)} dimensions, index has {dimensions}"

    timestamp = now or datetime.now(timezone.utc)
    new_id = id_factory or (lambda: str(uuid4()))
    chunk = {
        "id": new_id(),
        "tenant_id": payload["tenant_id"],
        "knowledge_id": payload["knowledge_id"],
        "knowledge_base_id": payload["knowledge_base_id"],
        "content": source["content"],
        "chunk_type": "image_vector",
        "parent_chunk_id": payload["parent_chunk_id"],
        "is_enabled": True,
        "flags": 1,
        "status": 0,
        "image_info": source["image_info"],
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    try:
        repository.create_chunks([chunk])
    except Exception as exc:
        return f"failed: {exc}"

    index_row = {
        "content": chunk["content"],
        "source_id": chunk["id"],
        "source_type": IMAGE_SOURCE_TYPE,
        "chunk_id": chunk["id"],
        "knowledge_id": chunk["knowledge_id"],
        "knowledge_base_id": chunk["knowledge_base_id"],
        "is_enabled": True,
    }
    try:
        vector_index.batch_index_vectors(model, [index_row], [image_vector])
    except Exception as exc:
        # Preserve the stored chunk as unindexed. A reparsing pass replaces it.
        return f"failed: {exc}"

    try:
        stored_chunk = dict(repository.get_chunk_by_id_only(chunk["id"]))
        stored_chunk["status"] = CHUNK_STATUS_INDEXED
        repository.update_chunk(stored_chunk)
    except Exception:
        # Go logs status update errors but reports the completed index operation.
        pass
    return "indexed"
