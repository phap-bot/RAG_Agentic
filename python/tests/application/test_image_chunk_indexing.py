from rag_agentic.application.image_indexing import index_image_chunks


class Repository:
    def __init__(self, chunks, fetch_errors=None, update_errors=None):
        self.chunks = {chunk["id"]: dict(chunk) for chunk in chunks}
        self.fetch_errors = fetch_errors or set()
        self.update_errors = update_errors or set()
        self.updated = []

    def get_chunk_by_id_only(self, chunk_id):
        if chunk_id in self.fetch_errors:
            raise LookupError("chunk missing")
        return self.chunks[chunk_id]

    def update_chunk(self, chunk):
        if chunk["id"] in self.update_errors:
            raise OSError("update failed")
        self.chunks[chunk["id"]] = dict(chunk)
        self.updated.append(chunk["id"])


class TextIndex:
    def __init__(self, error=None):
        self.error = error
        self.model = None
        self.rows = []

    def batch_index(self, model, rows):
        self.model = model
        if self.error:
            raise self.error
        self.rows.extend(rows)


def _chunks():
    return [
        {
            "id": "ocr", "content": "Invoice 12", "chunk_type": "image_ocr",
            "knowledge_id": "k", "knowledge_base_id": "kb", "is_enabled": True,
            "status": 1,
        },
        {
            "id": "caption", "content": "A receipt", "chunk_type": "image_caption",
            "knowledge_id": "k", "knowledge_base_id": "kb", "is_enabled": False,
            "status": 1,
        },
    ]


def test_indexes_ocr_and_caption_as_text_sources_then_marks_database_rows_indexed():
    chunks = _chunks()
    repository = Repository(chunks)
    engine, model = TextIndex(), object()

    image_index_eligible = index_image_chunks(
        chunks=chunks,
        needs_embedding_model=True,
        repository=repository,
        embedding_model=model,
        text_index=engine,
    )

    assert engine.model is model
    assert image_index_eligible is True
    assert engine.rows == [
        {
            "content": "Invoice 12", "source_id": "ocr", "source_type": 0,
            "chunk_id": "ocr", "knowledge_id": "k", "knowledge_base_id": "kb",
            "is_enabled": True,
        },
        {
            "content": "A receipt", "source_id": "caption", "source_type": 0,
            "chunk_id": "caption", "knowledge_id": "k", "knowledge_base_id": "kb",
            "is_enabled": False,
        },
    ]
    assert [repository.chunks[chunk_id]["status"] for chunk_id in ("ocr", "caption")] == [2, 2]


def test_skips_embedding_pipeline_but_marks_chunks_indexed_for_wiki_only_kb():
    chunks = _chunks()
    repository = Repository(chunks)
    engine = TextIndex()

    image_index_eligible = index_image_chunks(
        chunks=chunks,
        needs_embedding_model=False,
        repository=repository,
        embedding_model=None,
        text_index=None,
    )

    assert not engine.rows
    assert image_index_eligible is False
    assert [repository.chunks[chunk_id]["status"] for chunk_id in ("ocr", "caption")] == [2, 2]


def test_does_not_mark_chunks_indexed_when_text_indexing_fails():
    chunks = _chunks()
    repository = Repository(chunks)
    engine = TextIndex(ConnectionError("embedding/index failed"))

    image_index_eligible = index_image_chunks(
        chunks=chunks,
        needs_embedding_model=True,
        repository=repository,
        embedding_model=object(),
        text_index=engine,
    )

    assert [repository.chunks[chunk_id]["status"] for chunk_id in ("ocr", "caption")] == [1, 1]
    assert image_index_eligible is False


def test_status_read_and_update_failures_do_not_undo_successful_indexing():
    chunks = _chunks()
    repository = Repository(chunks, fetch_errors={"ocr"}, update_errors={"caption"})
    engine = TextIndex()

    index_image_chunks(
        chunks=chunks,
        needs_embedding_model=True,
        repository=repository,
        embedding_model=object(),
        text_index=engine,
    )

    assert len(engine.rows) == 2
    assert repository.chunks["ocr"]["status"] == 1
    assert repository.chunks["caption"]["status"] == 1
