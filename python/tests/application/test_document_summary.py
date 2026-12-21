import json

import pytest

from rag_agentic.application.document_summary import (
    DocumentSummary,
    EmptySummaryOutputError,
    InsufficientSummaryContentError,
    KnowledgeProfile,
    TruncatedStructuredSummaryError,
    UnusableStructuredSummaryError,
    build_summary_chunk_content,
    custom_metadata_text,
    enrich_summary_images,
    parse_document_summary_output,
    prepare_summary_input,
    reconstruct_summary_content,
    sample_long_content,
    sort_summary_chunks,
    validate_summary_response,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.models.api import ChatResponse


def _chunk(
    identifier: str,
    content: str,
    *,
    start: int = 0,
    end: int = 0,
    index: int = 0,
    revision: int = 0,
    enabled: bool = True,
) -> ChunkRecord:
    return ChunkRecord(
        id=identifier,
        knowledge_id="doc-1",
        content=content,
        chunk_index=index,
        content_revision=revision,
        enabled=enabled,
        start_at=start,
        end_at=end,
    )


def test_parser_offsets_reconstruct_overlapping_text_chunks():
    chunks = (
        _chunk("second", "cdef", start=2, end=6, index=2),
        _chunk("first", "abcd", start=0, end=4, index=1),
    )

    assert reconstruct_summary_content(chunks) == "abcdef"
    assert [chunk.id for chunk in sort_summary_chunks(chunks)] == ["first", "second"]


def test_edited_chunks_use_index_order_and_skip_disabled_content():
    chunks = (
        _chunk("later", "New second", index=2, revision=1),
        _chunk("disabled", "old text", index=1, revision=1, enabled=False),
        _chunk("first", "New first", index=0),
    )

    assert reconstruct_summary_content(chunks) == "New first\n\nNew second"


def test_long_content_sampling_respects_unicode_rune_limit_and_marks_gaps():
    content = "前" * 500 + "中" * 500 + "後" * 500
    sampled = sample_long_content(content, 250)

    assert len(sampled) == 250
    assert sampled.startswith("前")
    assert sampled.endswith("後")
    assert sampled.count("[...content omitted...]") == 2


def test_nonpositive_input_limit_uses_the_go_compatible_default():
    prepared = prepare_summary_input("x" * 9_000, max_input_chars=0)

    assert len(prepared) == 8_192
    assert prepared.count("[...content omitted...]") == 2


def test_custom_metadata_is_sorted_and_only_user_values_are_rendered():
    value = {"zeta": " last  value ", "alpha": "first", "ignored": None}

    assert custom_metadata_text(value) == "alpha: first\nzeta: last value"
    assert prepare_summary_input("body text long enough", value).startswith(
        "Document metadata:\nalpha: first\nzeta: last value\n\nDocument content:"
    )


def test_metadata_must_not_make_an_image_placeholder_sufficient_text():
    with pytest.raises(InsufficientSummaryContentError):
        prepare_summary_input("![diagram](asset://private)", {"caption": "not body"})


def test_image_dominated_summary_uses_caption_and_ocr_but_text_heavy_uses_caption_only():
    text = _chunk("text", "![diagram](asset://figure)", start=0, end=28)
    child = ChunkRecord(
        id="caption",
        knowledge_id="doc-1",
        content="",
        chunk_type="image_caption",
        parent_chunk_id="text",
        image_info_json=json.dumps(
            [
                {
                    "url": "asset://figure",
                    "caption": "Network topology",
                    "ocr_text": "Router A connects to Router B",
                }
            ]
        ),
    )

    image_dominated = enrich_summary_images(text.content, (text, child))
    text_heavy = enrich_summary_images(
        "Native content. " * 30 + text.content, (text, child)
    )

    assert "<image_caption>Network topology</image_caption>" in image_dominated
    assert "<image_ocr>Router A connects to Router B</image_ocr>" in image_dominated
    assert "<image_caption>Network topology</image_caption>" in text_heavy
    assert "<image_ocr>" not in text_heavy


def test_summary_output_accepts_json_fences_and_normalizes_profile():
    result = parse_document_summary_output(
        '```json\n{"summary":"  Detailed summary ","gist":"  headline\\n here ",'
        '"topics":[" RAG ","rag.","LLM"],"doc_type":" report ",'
        '"typical_question":" What does it cover? "}\n```'
    )

    assert result.summary == "Detailed summary"
    assert result.profile == KnowledgeProfile(
        gist="headline here",
        topics=("RAG", "LLM"),
        doc_type="report",
        typical_question="What does it cover?",
    )
    assert build_summary_chunk_content(result.summary, result.profile) == (
        "# Summary\nheadline here\n\nDetailed summary"
    )


@pytest.mark.parametrize(
    "output",
    [
        '{"summary": "unfinished',
        '{"topics":["only topic"]}',
        '[{"summary":"not an object"}]',
    ],
)
def test_json_shaped_output_without_a_usable_summary_is_rejected(output: str):
    with pytest.raises(UnusableStructuredSummaryError):
        parse_document_summary_output(output)


def test_plain_text_remains_a_compatible_summary_and_gist_can_fallback():
    assert (
        parse_document_summary_output("Plain legacy summary").summary
        == "Plain legacy summary"
    )
    assert parse_document_summary_output('{"gist":"One-line gist"}') == DocumentSummary(
        "One-line gist", KnowledgeProfile(gist="One-line gist")
    )


def test_summary_repairs_unescaped_quotes_inside_json_string_values():
    result = parse_document_summary_output(
        '{"summary":"通过"参数"模块"完成配置"}'
    )

    assert result.summary == '通过"参数"模块"完成配置'


def test_empty_and_truncated_responses_are_classified_before_parsing():
    with pytest.raises(EmptySummaryOutputError):
        validate_summary_response(ChatResponse(content="<think>internal</think>  "))
    with pytest.raises(TruncatedStructuredSummaryError):
        validate_summary_response(
            ChatResponse(content='{"summary":"partial', finish_reason="length")
        )
    assert (
        validate_summary_response(
            ChatResponse(content="Plain but usable", finish_reason="length")
        )
        == "Plain but usable"
    )


def test_model_response_may_include_prose_around_balanced_json():
    result = parse_document_summary_output(
        'Here is the profile: {"summary":"Useful result"} trailing text'
    )

    assert result == DocumentSummary("Useful result")


def test_profile_bounds_and_deduplicates_output_fields():
    profile = KnowledgeProfile.normalize(
        {
            "gist": "g" * 130,
            "topics": ["  C#  ", "C#", "Python", "x", "y", "z", "extra"],
            "doc_type": "d" * 45,
            "typical_question": "q" * 170,
        }
    )

    assert profile is not None
    assert len(profile.gist) == 120
    assert profile.topics == ("C#", "Python", "x", "y", "z")
    assert len(profile.doc_type) == 40
    assert len(profile.typical_question) == 160
