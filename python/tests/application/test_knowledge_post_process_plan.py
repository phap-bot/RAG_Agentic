from rag_agentic.application.knowledge_post_process_plan import (
    chunk_has_extractable_text,
    plan_knowledge_post_process,
    select_graph_chunks,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord


def _chunk(
    chunk_id,
    content,
    chunk_type="text",
    *,
    parent="",
    start=0,
    tenant_id=7,
    knowledge_id="doc",
    knowledge_base_id="kb",
):
    return ChunkRecord(
        id=chunk_id,
        tenant_id=tenant_id,
        knowledge_id=knowledge_id,
        knowledge_base_id=knowledge_base_id,
        content=content,
        chunk_type=chunk_type,
        parent_chunk_id=parent,
        start_at=start,
    )


def test_chunk_has_extractable_text_strips_images_but_keeps_ocr_and_caption_text():
    assert not chunk_has_extractable_text("  ![page](resource://scan) \n")
    assert not chunk_has_extractable_text('<image url="x"><image_original>![x](x)</image_original></image>')
    assert not chunk_has_extractable_text('<img src="local://x.png">')
    assert chunk_has_extractable_text(
        '<image url="x"><image_ocr>Recognized words</image_ocr></image>'
    )
    assert not chunk_has_extractable_text(r'![a](images/a.png "title with ) paren")')


def test_graph_selection_keeps_scanned_ocr_and_text_but_drops_caption_and_figure_ocr():
    chunks = [
        _chunk("text-link", "![page](resource://scan)"),
        _chunk("ocr-scanned", "第1章 総則", "image_ocr", parent="text-link"),
        _chunk("caption-scanned", "a scanned page", "image_caption", parent="text-link"),
        _chunk("text-prose", "Contract between Alice and Bob."),
        _chunk("ocr-figure", "ACME logo", "image_ocr", parent="text-prose"),
        _chunk("ocr-orphan", "standalone OCR", "image_ocr"),
        _chunk("text-paren-image", r'![a](images/a.png "title with ) paren")'),
        None,
    ]

    assert [chunk.id for chunk in select_graph_chunks(chunks)] == [
        "ocr-scanned", "text-prose", "ocr-orphan"
    ]


def test_plan_counts_summary_question_wiki_and_graph_slots_exactly():
    chunks = [
        _chunk("text-link", "![page](resource://scan)"),
        _chunk("ocr-scanned", "scanned page text", "image_ocr", parent="text-link"),
        _chunk("caption", "visual description", "image_caption", parent="text-link"),
        _chunk("text-prose", "Contract between Alice and Bob."),
        _chunk("ocr-figure", "ACME logo", "image_ocr", parent="text-prose"),
    ]

    plan = plan_knowledge_post_process(
        chunks,
        summary_enabled=True,
        question_generation_enabled=True,
        needs_embedding_model=True,
        graph_enabled=True,
        wiki_auto_generate_enabled=True,
        auto_tag_enabled=True,
        knowledge_base_type="document",
    )

    assert [chunk.id for chunk in plan.text_chunks] == [
        "text-link", "ocr-scanned", "caption", "text-prose", "ocr-figure"
    ]
    assert [chunk.id for chunk in plan.graph_chunks] == ["ocr-scanned", "text-prose"]
    assert [chunk.id for chunk in plan.question_chunks] == ["text-prose"]
    assert plan.question_batches[0].chunk_ids == ("text-prose",)
    assert plan.question_batches[0].question_count == 3
    assert plan.will_spawn_auto_tag
    assert plan.expected_subtasks == 5  # summary + question + wiki + two graph tasks


def test_question_generation_batches_are_sorted_and_include_adjacent_boundary_ids():
    chunks = [
        _chunk(f"chunk-{index:02d}", f"substantive content {index}", start=index)
        for index in reversed(range(41))
    ]
    plan = plan_knowledge_post_process(
        chunks,
        summary_enabled=False,
        question_generation_enabled=True,
        needs_embedding_model=True,
        graph_enabled=False,
        wiki_auto_generate_enabled=False,
        auto_tag_enabled=False,
        question_count=12,
    )

    assert len(plan.question_batches) == 3
    assert plan.question_batches[0].batch_index == 0
    assert plan.question_batches[0].chunk_ids == tuple(f"chunk-{i:02d}" for i in range(20))
    assert plan.question_batches[0].previous_chunk_id == ""
    assert plan.question_batches[0].next_chunk_id == "chunk-20"
    assert plan.question_batches[0].question_count == 10
    assert plan.question_batches[1].previous_chunk_id == "chunk-19"
    assert plan.question_batches[1].next_chunk_id == "chunk-40"
    assert plan.question_batches[2].chunk_ids == ("chunk-40",)
    assert plan.question_batches[2].previous_chunk_id == "chunk-39"
    assert plan.question_batches[2].next_chunk_id == ""
    assert plan.expected_subtasks == 3


def test_autotag_is_document_scoped_and_not_counted_as_pending_subtask():
    chunks = [_chunk("text", "short document text")]
    plan = plan_knowledge_post_process(
        chunks,
        summary_enabled=False,
        question_generation_enabled=True,
        needs_embedding_model=False,
        graph_enabled=False,
        wiki_auto_generate_enabled=False,
        auto_tag_enabled=True,
        knowledge_base_type="wiki",
    )

    assert not plan.will_spawn_question
    assert not plan.will_spawn_auto_tag
    assert plan.expected_subtasks == 0


def test_enabled_autotag_without_other_enrichment_does_not_hold_completion_gate():
    plan = plan_knowledge_post_process(
        [_chunk("text", "short document text")],
        summary_enabled=False,
        question_generation_enabled=False,
        needs_embedding_model=False,
        graph_enabled=False,
        wiki_auto_generate_enabled=False,
        auto_tag_enabled=True,
    )

    assert plan.will_spawn_auto_tag
    assert plan.expected_subtasks == 0
