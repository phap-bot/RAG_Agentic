from hashlib import md5

from rag_agentic.application.chat_merge_deduplication import (
    IMAGE_VECTOR_MATCH_METADATA_KEY,
    build_content_signature,
    capture_image_evidence,
    deduplicate_chat_results,
    is_image_evidence,
    normalize_content,
    remove_partial_overlaps,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(
    identifier,
    content,
    *,
    chunk_type="text",
    parent_chunk_id="",
    match_type=0,
    score=0.5,
    image_info_json="",
    metadata=None,
    matched_images=(),
    knowledge_base_id="kb",
):
    return SearchHit(
        identifier,
        PassageSource(content),
        score,
        match_type=match_type,
        knowledge_id="doc",
        knowledge_base_id=knowledge_base_id,
        chunk_type=chunk_type,
        parent_chunk_id=parent_chunk_id,
        image_info_json=image_info_json,
        metadata=metadata,
        matched_images=matched_images,
    )


def test_content_signature_matches_go_case_and_unicode_whitespace_rules():
    normalized = "café a b"

    assert build_content_signature("  CAFÉ\tA\nB  ") == md5(normalized.encode()).hexdigest()
    assert build_content_signature(" \t\n ") == ""


def test_content_normalization_uses_go_simple_lowercase_and_space_table():
    assert normalize_content("  İ  A\u001cB\n") == "i a\u001cb"
    assert build_content_signature("İ A") == md5(b"i a").hexdigest()


def test_dedup_uses_id_and_content_but_keeps_distinct_siblings():
    results = (
        hit("same-id", "original passage"),
        hit("same-id", "different body"),
        hit("sibling-a", "distinct passage", parent_chunk_id="parent"),
        hit("sibling-b", "another passage", parent_chunk_id="parent"),
        hit("format-copy", "  ANOTHER\tPASSAGE\n"),
    )

    unique = deduplicate_chat_results(results)

    assert [result.id for result in unique] == ["same-id", "sibling-a", "sibling-b"]
    assert unique[0].passage.content == "original passage"


def test_signature_duplicate_inherits_image_vector_reference_without_mutating_alias():
    image_url = "resource://matched-image"
    shared_metadata = {"source": "caption"}
    caption = hit(
        "caption",
        "same merged passage",
        metadata=shared_metadata,
        knowledge_base_id="caption-kb",
    )
    vector = hit(
        "vector",
        " SAME   MERGED\nPASSAGE ",
        chunk_type="image_vector",
        image_info_json='[{"url":"' + image_url + '"}]',
    )

    unique = deduplicate_chat_results((caption, vector))

    assert [result.id for result in unique] == ["caption"]
    assert unique[0].matched_images == (
        {"chunk_id": "vector", "knowledge_base_id": "kb", "url": image_url},
    )
    assert unique[0].metadata == {
        "source": "caption",
        IMAGE_VECTOR_MATCH_METADATA_KEY: "true",
    }
    assert shared_metadata == {"source": "caption"}
    assert not caption.matched_images
    assert caption.metadata == shared_metadata


def test_only_image_vector_evidence_is_inherited():
    kept = hit("kept", "same passage")
    caption = hit("caption", " SAME   PASSAGE ", chunk_type="image_caption")

    result = deduplicate_chat_results((kept, caption))[0]

    assert result.metadata is None
    assert result.matched_images == ()


def test_history_image_vector_does_not_guess_an_image_address():
    history = hit(
        "history-image",
        "image caption",
        chunk_type="image_vector",
        match_type=3,
        image_info_json='[{"url":"resource://unrelated"}]',
    )

    captured = capture_image_evidence(history)

    assert captured is history
    assert captured.matched_images == ()
    assert is_image_evidence(history)


def test_capture_uses_original_url_and_rejects_invalid_image_info_shapes():
    original = hit(
        "vector",
        "caption",
        chunk_type="image_vector",
        image_info_json='[{"url":"","original_url":"resource://original"}]',
    )
    invalid = hit(
        "invalid-vector",
        "caption",
        chunk_type="image_vector",
        image_info_json='[{"url":"resource://unsafe","start_pos":"not-an-int"}]',
    )

    captured = capture_image_evidence(original)

    assert captured.matched_images == (
        {"chunk_id": "vector", "knowledge_base_id": "kb", "url": "resource://original"},
    )
    assert capture_image_evidence(invalid).matched_images == ()


def test_capture_matches_go_null_image_info_slice_elements():
    vector = hit(
        "vector-with-null-sibling",
        "caption",
        chunk_type="image_vector",
        image_info_json='[{"url":"resource://image"},null]',
    )

    captured = capture_image_evidence(vector)

    assert captured.matched_images == (
        {"chunk_id": "vector-with-null-sibling", "knowledge_base_id": "kb", "url": "resource://image"},
    )


def test_blank_content_has_no_signature_and_is_not_deduplicated():
    unique = deduplicate_chat_results((hit("blank-a", "  \n"), hit("blank-b", "\t")))

    assert [result.id for result in unique] == ["blank-a", "blank-b"]


def test_id_duplicate_does_not_inherit_image_evidence():
    first = hit("same", "text body")
    image_copy = hit(
        "same",
        "different body",
        chunk_type="image_vector",
        image_info_json='[{"url":"resource://image"}]',
    )

    unique = deduplicate_chat_results((first, image_copy))

    assert len(unique) == 1
    assert unique[0].matched_images == ()
    assert unique[0].metadata is None


def test_partial_overlap_collapses_near_duplicate_by_score_and_keeps_tie_first():
    short = hit("short", "renewal window two months borrowing", match_type=0)
    long = hit("long", "the borrowing window is two months and permits one renewal")

    assert [item.id for item in remove_partial_overlaps((short, long))] == ["long"]

    first = hit("first", "borrowing lasts two months", match_type=0)
    second = hit("second", "borrowing lasts two months and permits one one-month renewal")
    assert [item.id for item in remove_partial_overlaps((first, second))] == ["second"]


def test_partial_overlap_size_guard_and_distinct_facts():
    short = hit("short", "alpha beta gamma delta epsilon zeta eta theta sigma")
    page = hit(
        "page",
        ("alpha beta gamma delta epsilon zeta eta theta kappa lambda mu nu xi omicron pi rho filler " * 20)
        + " word1 word2 word3 word4 word5 word6 word7 word8 word9 word10",
    )
    assert [item.id for item in remove_partial_overlaps((short, page))] == ["short", "page"]

    signing = "产品 X 标准问题 是否满足签名速度 200000 适用场景 生产环境部署"
    keygen = "产品 X 标准问题 是否满足密钥生成 300000 适用场景 生产环境部署"
    assert len(remove_partial_overlaps((hit("sign", signing), hit("keygen", keygen)))) == 2


def test_partial_overlap_kept_hit_inherits_image_vector_evidence():
    caption = hit("caption", "borrowing lasts two months", score=0.9)
    vector = hit(
        "vector",
        "borrowing lasts two months and permits one renewal",
        chunk_type="image_vector",
        image_info_json='[{"url":"resource://evidence"}]',
        knowledge_base_id="image-kb",
    )

    kept = remove_partial_overlaps((caption, vector))[0]

    assert kept.id == "caption"
    assert kept.matched_images == (
        {"chunk_id": "vector", "knowledge_base_id": "image-kb", "url": "resource://evidence"},
    )
    assert kept.metadata == {IMAGE_VECTOR_MATCH_METADATA_KEY: "true"}


def test_partial_overlap_stops_comparing_removed_outer_hit():
    combined = hit("combined", "alpha beta gamma", score=0.5)
    first = hit("first", "alpha beta", score=0.9)
    second = hit(
        "second",
        "beta gamma",
        score=0.3,
        chunk_type="image_vector",
        image_info_json='[{"url":"resource://second"}]',
    )

    remaining = remove_partial_overlaps((combined, first, second))

    assert {item.id for item in remaining} == {"first", "second"}

