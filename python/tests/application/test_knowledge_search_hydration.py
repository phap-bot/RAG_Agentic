from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_hydration import (
    MATCH_NEARBY,
    MATCH_PARENT,
    MATCH_RELATION,
    ChunkRecord,
    KnowledgeRecord,
    KnowledgeSearchHydrator,
)


class StorageStub:
    def __init__(self, knowledge=(), chunks=(), *, fail_enrichment=False):
        self.knowledge = {record.id: record for record in knowledge}
        self.chunks = {record.id: record for record in chunks}
        self.knowledge_calls = []
        self.chunk_calls = []
        self.enrichment_calls = []
        self.fail_enrichment = fail_enrichment

    def fetch_knowledge_by_ids(self, tenant_id, ids):
        self.knowledge_calls.append((tenant_id, tuple(ids)))
        return [self.knowledge[item] for item in ids if item in self.knowledge]

    def fetch_chunks_by_ids(self, tenant_id, ids):
        self.chunk_calls.append((tenant_id, tuple(ids)))
        return [self.chunks[item] for item in ids if item in self.chunks]

    def enrich_image_info_only(self, results):
        self.enrichment_calls.append(tuple(result.id for result in results))
        if self.fail_enrichment:
            raise RuntimeError("image repository unavailable")
        return {}


def hit(chunk_id, *, score=0.7, content="matched", revision=0):
    return SearchIndexHit(
        chunk_id,
        f"knowledge-{chunk_id}",
        "kb",
        score,
        vector_score=0.61,
        content=content,
    )


def knowledge(identifier, **kwargs):
    return KnowledgeRecord(identifier, knowledge_base_id="kb", **kwargs)


def chunk(identifier, **kwargs):
    return ChunkRecord(identifier, f"knowledge-{identifier}", f"body {identifier}", **kwargs)


def test_revision_mismatch_does_not_spend_primary_slot_and_duplicate_is_removed():
    storage = StorageStub(
        [knowledge("knowledge-old"), knowledge("knowledge-good")],
        [
            ChunkRecord("old", "knowledge-old", "stale", content_revision=2),
            ChunkRecord("good", "knowledge-good", "current", content_revision=1),
        ],
    )
    hydrator = KnowledgeSearchHydrator(storage)

    results = hydrator.process(
        7,
        [hit("old"), hit("good", score=0.9), hit("good", score=0.8)],
        1,
        True,
        {"old": 1, "good": 1},
    )

    assert [result.id for result in results] == ["good"]
    assert results[0].score == 0.9
    assert results[0].vector_score == 0.61


def test_cancelled_missing_disabled_unready_and_unsupported_rows_are_filtered():
    storage = StorageStub(
        [knowledge("knowledge-cancelled", parse_status="cancelled"), knowledge("knowledge-ok")],
        [
            ChunkRecord("cancelled", "knowledge-cancelled", "body"),
            ChunkRecord("disabled", "knowledge-ok", "body", enabled=False),
            ChunkRecord("processing", "knowledge-ok", "body", index_status="processing"),
            ChunkRecord("failed", "knowledge-ok", "body", index_status="failed"),
            ChunkRecord("parent", "knowledge-ok", "body", chunk_type="parent_text"),
            ChunkRecord("valid", "knowledge-ok", "body"),
        ],
    )

    results = KnowledgeSearchHydrator(storage).process(
        7,
        [
            hit("cancelled", score=0.99),
            hit("missing"),
            hit("disabled"),
            hit("processing"),
            hit("failed"),
            hit("parent"),
            SearchIndexHit("valid", "knowledge-ok", "kb", 0.5),
        ],
        5,
        True,
    )

    assert [result.id for result in results] == ["valid"]
    assert storage.knowledge_calls == [(7, ("knowledge-cancelled", "knowledge-missing", "knowledge-disabled", "knowledge-processing", "knowledge-failed", "knowledge-parent", "knowledge-ok"))]


def test_parent_related_and_text_neighbors_are_returned_after_primary_with_scores():
    storage = StorageStub(
        [knowledge("knowledge-primary")],
        [
            ChunkRecord(
                "primary",
                "knowledge-primary",
                "main",
                parent_chunk_id="parent",
                relation_chunks_json='["related", "parent", "related"]',
                next_chunk_id="next",
                previous_chunk_id="prev",
            ),
            ChunkRecord("parent", "knowledge-primary", "context", chunk_type="summary"),
            ChunkRecord("related", "knowledge-primary", "linked"),
            ChunkRecord("next", "knowledge-primary", "following"),
            ChunkRecord("prev", "knowledge-primary", "preceding"),
        ],
    )

    results = KnowledgeSearchHydrator(storage).process(7, [hit("primary")], 1, False)

    assert [result.id for result in results] == ["primary", "parent", "related", "next", "prev"]
    assert [result.match_type for result in results] == [0, MATCH_PARENT, MATCH_RELATION, MATCH_NEARBY, MATCH_NEARBY]
    assert [result.score for result in results] == [0.7, 0.7, 0.0, 0.0, 0.0]
    assert storage.chunk_calls == [(7, ("primary",)), (7, ("parent", "related", "next", "prev"))]


def test_image_child_fetches_second_parent_level_and_enrichment_errors_are_best_effort():
    storage = StorageStub(
        [knowledge("knowledge-image")],
        [
                ChunkRecord(
                    "image",
                    "knowledge-image",
                    "caption",
                    chunk_type="image_ocr",
                    parent_chunk_id="text-parent",
                ),
            ChunkRecord("text-parent", "knowledge-image", "text", parent_chunk_id="document"),
            ChunkRecord("document", "knowledge-image", "document context", chunk_type="summary"),
        ],
        fail_enrichment=True,
    )

    results = KnowledgeSearchHydrator(storage).process(7, [hit("image")], 1, False)

    assert [result.id for result in results] == ["image", "text-parent", "document"]
    assert [result.match_type for result in results] == [0, MATCH_PARENT, MATCH_PARENT]
    assert [result.score for result in results] == [0.7, 0.7, 0.7]
    assert storage.chunk_calls == [(7, ("image",)), (7, ("text-parent",)), (7, ("document",))]
    assert storage.enrichment_calls == [("image", "text-parent", "document")]


def test_skip_enrichment_does_not_fetch_context_but_still_enriches_image_info():
    storage = StorageStub(
        [knowledge("knowledge-main")],
        [ChunkRecord("main", "knowledge-main", "body", next_chunk_id="next")],
    )

    results = KnowledgeSearchHydrator(storage).process(7, [hit("main")], 1, True)

    assert [result.id for result in results] == ["main"]
    assert storage.chunk_calls == [(7, ("main",))]
    assert storage.enrichment_calls == [("main",)]


def test_hydration_preserves_go_search_result_fields_and_metadata_order():
    storage = StorageStub(
        [
            KnowledgeRecord(
                "knowledge-doc",
                knowledge_base_id="kb-doc",
                title="Title",
                source="url",
                channel="api",
                filename="file.pdf",
                description="Description",
                metadata_json='{"count":3,"active":true}',
                custom_metadata_json='{"z":"last","a":true,"skip":null}',
            )
        ],
        [
            ChunkRecord(
                "doc",
                "knowledge-doc",
                "body",
                knowledge_base_id="kb-chunk",
                content_revision=4,
                chunk_index=8,
                start_at=11,
                end_at=21,
                chunk_type="faq",
                parent_chunk_id="parent",
                metadata_json='{"questions":["question"]}',
                image_info_json='[]',
                context_header="# Section",
                source_locators=({"type": "pdf", "page": 2},),
            )
        ],
    )

    result = KnowledgeSearchHydrator(storage).process(
        7, [hit("doc", content="matched question")], 1, True
    )[0]

    assert result.id == "doc"
    assert result.passage.content == "body"
    assert result.passage.knowledge_title == "Title"
    assert result.passage.context_header == "# Section"
    assert result.passage.chunk_type == "faq"
    assert result.passage.result_id == "doc"
    assert result.chunk_index == result.seq == 8
    assert (result.start_at, result.end_at, result.content_revision) == (11, 21, 4)
    assert result.knowledge_base_id == "kb-doc"
    assert result.metadata == {"count": "3", "active": "true"}
    assert result.knowledge_custom_metadata == "a: true\nz: last"
    assert result.matched_content == "matched question"
    assert result.chunk_metadata_json == '{"questions":["question"]}'
    assert result.image_info_json == "[]"
    assert result.matched_images == ()
    assert result.source_locators == ({"type": "pdf", "page": 2},)
