import json

from rag_agentic.application.chat_merge_overlaps import (
    group_and_merge_current_content,
    merge_sequential_chunks,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(
    identifier,
    content,
    *,
    index=0,
    start=0,
    end=0,
    score=1.0,
    knowledge="doc",
    chunk_type="text",
    revision=0,
    rewritten=False,
    image_info="",
    source_locators=(),
    matched_images=(),
):
    return SearchHit(
        identifier,
        PassageSource(content, chunk_type=chunk_type, image_info_json=image_info),
        score,
        knowledge_id=knowledge,
        knowledge_base_id="kb",
        chunk_type=chunk_type,
        content_revision=revision,
        chunk_index=index,
        start_at=start,
        end_at=end,
        content_rewritten=rewritten,
        image_info_json=image_info,
        source_locators=source_locators,
        matched_images=matched_images,
    )


def test_trusted_overlap_uses_exact_coordinates_and_extends_span():
    first = hit("a", "a" * 80 + "b" * 20, index=1, start=0, end=100, score=0.5)
    second = hit("b", "b" * 20 + "c" * 100, index=2, start=80, end=200, score=0.8)

    merged = group_and_merge_current_content((first, second))

    assert len(merged) == 1
    assert merged[0].passage.content == "a" * 80 + "b" * 20 + "c" * 100
    assert merged[0].end_at == 200
    assert merged[0].score == 0.8
    assert merged[0].sub_chunk_ids == ("b",)
    assert not merged[0].content_rewritten


def test_trusted_adjacent_repeated_rows_are_never_trimmed_by_text_guessing():
    row = "| cell | cell |\n"
    first_body = "x" * 100 + row * 2
    second_body = row * 3 + "y" * 60
    first = hit("a", first_body, index=1, start=0, end=len(first_body))
    second = hit("b", second_body, index=2, start=len(first_body), end=len(first_body) + len(second_body))

    result = merge_sequential_chunks("doc", (first, second))[0]

    assert result.passage.content == first_body + second_body
    assert result.passage.content.count(row) == 5


def test_gaps_and_nonsequential_edited_chunks_remain_separate():
    first = hit("a", "a" * 50, index=1, start=0, end=50)
    gap = hit("gap", "b" * 50, index=2, start=70, end=120)
    edited = hit("edited", "distinct edited", index=4, start=50, end=65, revision=1)

    results = group_and_merge_current_content((first, gap, edited))

    assert {item.id for item in results} == {"a", "gap", "edited"}


def test_rewritten_contained_and_distinct_bodies_preserve_content_and_locators():
    outer = hit(
        "outer",
        "document body with a sufficiently long repeated section",
        index=1,
        score=0.5,
        source_locators=({"type": "pdf", "page": 1},),
    )
    inner = hit(
        "inner",
        "sufficiently long repeated section",
        index=2,
        score=0.9,
        source_locators=({"type": "pdf", "page": 2},),
    )
    distinct = hit("distinct", "new extracted fact", index=3, score=0.7)

    merged = merge_sequential_chunks("doc", (outer, inner, distinct))[0]

    assert "document body" in merged.passage.content
    assert "new extracted fact" in merged.passage.content
    assert merged.sub_chunk_ids == ("inner", "distinct")
    assert merged.source_locators == ({"type": "pdf", "page": 1}, {"type": "pdf", "page": 2})
    assert merged.score == 0.9


def test_image_evidence_and_image_info_survive_chunk_merge():
    first = hit(
        "caption",
        "first image caption",
        index=1,
        chunk_type="image_caption",
        image_info=json.dumps([{"url": "https://img/one", "caption": "first"}]),
    )
    vector = hit(
        "vector",
        "second image caption",
        index=2,
        chunk_type="image_caption",
        image_info=json.dumps([{"url": "https://img/two"}]),
        matched_images=({"chunk_id": "vector", "knowledge_base_id": "kb", "url": "https://img/two"},),
    )

    merged = merge_sequential_chunks("doc", (first, vector))[0]

    assert merged.matched_images == vector.matched_images
    assert merged.metadata == {"image_vector_match": "true"}
    assert [item["url"] for item in json.loads(merged.image_info_json)] == [
        "https://img/one",
        "https://img/two",
    ]


def test_image_info_merge_accepts_null_slice_items_like_go():
    first = hit(
        "first",
        "first image caption",
        index=1,
        chunk_type="image_caption",
        image_info='[null,{"url":"https://img/one"}]',
    )
    second = hit(
        "second",
        "second image caption",
        index=2,
        chunk_type="image_caption",
        image_info='[{"url":"https://img/two"}]',
    )

    merged = merge_sequential_chunks("doc", (first, second))[0]

    assert [item["url"] for item in json.loads(merged.image_info_json)] == [
        "https://img/one",
        "https://img/two",
    ]


def test_group_order_is_deterministic_for_score_and_ties():
    results = (
        hit("z", "z", knowledge="kb-b", score=0.7),
        hit("text", "t", chunk_type="text", score=0.8),
        hit("summary", "s", chunk_type="summary", score=0.8),
        hit("a", "a", knowledge="kb-a", score=0.7),
    )

    assert [item.id for item in group_and_merge_current_content(results)] == [
        "summary",
        "text",
        "a",
        "z",
    ]
