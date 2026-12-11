from datetime import datetime, timezone

from rag_agentic.application.image_indexing import index_image_vector
from rag_agentic.models.embedding_contracts import ImageInputLimits


class ImageModel:
    def __init__(self, vectors=None, error=None, dimensions=2, accepts_images=True):
        self.vectors = vectors or [[0.25, 0.75]]
        self.error = error
        self.dimensions = dimensions
        self.can_embed_images = accepts_images
        self.images = []

    def accepts_images(self):
        return self.can_embed_images

    def image_limits(self):
        return ImageInputLimits()

    def batch_embed_images(self, images):
        self.images.extend(images)
        if self.error:
            raise self.error
        return self.vectors

    def get_dimensions(self):
        return self.dimensions


class Repository:
    def __init__(self, create_error=None):
        self.chunks = {}
        self.create_error = create_error

    def create_chunks(self, chunks):
        if self.create_error:
            raise self.create_error
        for chunk in chunks:
            self.chunks[chunk["id"]] = dict(chunk)

    def get_chunk_by_id_only(self, chunk_id):
        return self.chunks[chunk_id]

    def update_chunk(self, chunk):
        self.chunks[chunk["id"]] = dict(chunk)


class VectorIndex:
    def __init__(self, error=None):
        self.error = error
        self.rows = []
        self.vectors = []

    def batch_index_vectors(self, model, rows, vectors):
        if self.error:
            raise self.error
        self.rows.extend(rows)
        self.vectors.extend(vectors)


def _image():
    from io import BytesIO
    from PIL import Image

    output = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(output, format="PNG")
    return output.getvalue()


def _payload(**overrides):
    values = {
        "tenant_id": 4,
        "knowledge_id": "knowledge",
        "knowledge_base_id": "kb",
        "parent_chunk_id": "parent",
        "image_url": "provider://image",
        "image_source_type": "image",
        "image_vector_enabled": None,
    }
    values.update(overrides)
    return values


def _chunks():
    image_info = '[{"url":"provider://image"}]'
    return [
        {"id": "ocr", "chunk_type": "image_ocr", "content": "TEXT", "image_info": image_info},
        {"id": "caption", "chunk_type": "image_caption", "content": "A chart", "image_info": image_info},
    ]


def test_indexes_image_vector_and_marks_persisted_chunk_indexed():
    repository, index, model = Repository(), VectorIndex(), ImageModel()
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)

    status = index_image_vector(
        knowledge_base={"vector_enabled": True, "image_vector_enabled": True},
        payload=_payload(), image_bytes=_image(), chunks=_chunks(), model=model,
        repository=repository, vector_index=index,
        id_factory=lambda: "vector-id", now=now,
    )

    assert status == "indexed"
    assert len(model.images) == 1
    assert model.images[0].mime_type == "image/png"
    chunk = repository.chunks["vector-id"]
    assert chunk["chunk_type"] == "image_vector"
    assert chunk["content"] == "A chart"
    assert chunk["image_info"] == _chunks()[0]["image_info"]
    assert chunk["parent_chunk_id"] == "parent"
    assert chunk["tenant_id"] == 4
    assert chunk["status"] == 2
    assert chunk["created_at"] is now
    assert index.rows == [{
        "content": "A chart", "source_id": "vector-id", "source_type": 3,
        "chunk_id": "vector-id", "knowledge_id": "knowledge",
        "knowledge_base_id": "kb", "is_enabled": True,
    }]
    assert index.vectors == [[0.25, 0.75]]


def test_uses_ocr_when_caption_is_absent():
    repository, index = Repository(), VectorIndex()

    status = index_image_vector(
        knowledge_base={"vector_enabled": True, "image_vector_enabled": True},
        payload=_payload(), image_bytes=_image(), chunks=_chunks()[:1],
        model=ImageModel(), repository=repository, vector_index=index,
        id_factory=lambda: "vector-id",
    )

    assert status == "indexed"
    assert repository.chunks["vector-id"]["content"] == "TEXT"


def test_skips_by_configuration_scanned_page_or_missing_text():
    enabled = {"vector_enabled": True, "image_vector_enabled": True}
    disabled = {"vector_enabled": True, "image_vector_enabled": False}
    for kb, payload, chunks, expected in (
        (disabled, _payload(), _chunks(), ""),
        (enabled, _payload(image_vector_enabled=False), _chunks(), ""),
        (enabled, _payload(image_vector_enabled=True), _chunks(), "indexed"),
        (enabled, _payload(image_source_type="scanned_pdf"), _chunks(), "skipped: scanned page"),
        (enabled, _payload(), [], "skipped: no caption or OCR text"),
    ):
        repository, index, model = Repository(), VectorIndex(), ImageModel()
        status = index_image_vector(
            knowledge_base=kb, payload=payload, image_bytes=_image(), chunks=chunks,
            model=model, repository=repository, vector_index=index,
            id_factory=lambda: "vector-id",
        )
        assert status == expected
        assert len(model.images) == int(expected == "indexed")


def test_override_cannot_enable_when_vector_search_is_disabled():
    repository, index, model = Repository(), VectorIndex(), ImageModel()

    status = index_image_vector(
        knowledge_base={"vector_enabled": False, "image_vector_enabled": True},
        payload=_payload(image_vector_enabled=True), image_bytes=_image(),
        chunks=_chunks(), model=model, repository=repository, vector_index=index,
    )

    assert status == ""
    assert not model.images
    assert not repository.chunks


def test_returns_failure_without_persisting_when_embedding_dimensions_differ():
    repository, index = Repository(), VectorIndex()

    status = index_image_vector(
        knowledge_base={"vector_enabled": True, "image_vector_enabled": True},
        payload=_payload(), image_bytes=_image(), chunks=_chunks(),
        model=ImageModel(vectors=[[1.0]], dimensions=2), repository=repository,
        vector_index=index,
    )

    assert status == "failed: 1 dimensions, index has 2"
    assert not repository.chunks
    assert not index.rows


def test_index_failure_leaves_saved_chunk_unindexed():
    repository = Repository()

    status = index_image_vector(
        knowledge_base={"vector_enabled": True, "image_vector_enabled": True},
        payload=_payload(), image_bytes=_image(), chunks=_chunks(),
        model=ImageModel(), repository=repository,
        vector_index=VectorIndex(ConnectionError("index unavailable")),
        id_factory=lambda: "vector-id",
    )

    assert status == "failed: index unavailable"
    assert repository.chunks["vector-id"]["status"] == 0


def test_image_model_and_embed_failures_do_not_persist_chunks():
    knowledge_base = {"vector_enabled": True, "image_vector_enabled": True}
    repository, index, model = Repository(), VectorIndex(), ImageModel(accepts_images=False)
    status = index_image_vector(
        knowledge_base=knowledge_base, payload=_payload(), image_bytes=_image(),
        chunks=_chunks(), model=model, repository=repository, vector_index=index,
    )
    assert status == ""
    assert not repository.chunks

    model = ImageModel(error=ConnectionError("embedding unavailable"))
    status = index_image_vector(
        knowledge_base=knowledge_base, payload=_payload(), image_bytes=_image(),
        chunks=_chunks(), model=model, repository=repository, vector_index=index,
    )
    assert status == "failed: embedding unavailable"
    assert not repository.chunks


def test_chunk_persistence_failure_does_not_send_vector_to_index():
    index = VectorIndex()
    status = index_image_vector(
        knowledge_base={"vector_enabled": True, "image_vector_enabled": True},
        payload=_payload(), image_bytes=_image(), chunks=_chunks(),
        model=ImageModel(), repository=Repository(create_error=OSError("database down")),
        vector_index=index,
    )

    assert status == "failed: database down"
    assert not index.rows
