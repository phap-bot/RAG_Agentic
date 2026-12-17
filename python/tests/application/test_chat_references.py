from rag_agentic.application.chat_references import (
    ChatDataAnalysisFailure,
    ChatReference,
    ChatReferenceInput,
    enriched_chat_passage,
    prepare_chat_references,
    prepare_messages_with_search_results,
)
from rag_agentic.application.chat_completion import encode_model_messages
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.api import Message
from rag_agentic.models.rerank_passage import PassageSource


def _reference(
    chunk_id,
    content,
    *,
    chunk_type="text",
    knowledge_id="doc-a",
    kb_id="kb-a",
    title="Guide",
    **values,
):
    return ChatReference(
        id=chunk_id,
        content=content,
        knowledge_id=knowledge_id,
        knowledge_base_id=kb_id,
        knowledge_title=title,
        chunk_type=chunk_type,
        **values,
    )


def _prepare(results, **kwargs):
    return prepare_chat_references(
        ChatReferenceInput(
            messages=[
                Message(role="system", content="Use these sources: {{contexts}}"),
                Message(role="user", content="Question: {{contexts}}"),
            ],
            rendered_contexts="{{contexts}}",
            merge_results=results,
            **kwargs,
        )
    )


def test_reference_context_uses_request_local_handles_and_shared_decoder():
    prepared = _prepare([_reference("chunk-1", "first passage")])

    assert prepared.messages[0].content.count("## Source handling protocol") == 1
    assert '<document id="doc://1" kb="kb://1" title="Guide">' in prepared.messages[-1].content
    assert '<chunk id="chunk://1" index="0" view="full" type="text">' in prepared.messages[-1].content
    assert "chunk-1" not in prepared.messages[-1].content
    assert prepared.model_context.decode_output_text("<ref id=\"chunk://1\"/>") == (
        '<kb doc="Guide" chunk_id="chunk-1" kb_id="kb-a" />'
    )
    encoded = encode_model_messages(prepared.messages, prepared.model_context)
    assert encoded[0].content.count("## Source handling protocol") == 1


def test_faq_priority_is_stable_and_web_sources_render_separately():
    prepared = _prepare(
        [
            _reference("chunk-1", "normal evidence"),
            _reference("faq-1", "Q: question\nAnswer: faq", chunk_type="faq"),
            ChatReference(
                id="https://example.test/page",
                content="web snippet",
                knowledge_title="Example",
                knowledge_source="WEB_SEARCH",
                metadata={"published_at": "2025-01-01"},
            ),
            _reference("faq-2", "Q: second\nAnswer: two", chunk_type="faq"),
        ],
        faq_priority_enabled=True,
    )

    prompt = prepared.messages[-1].content
    assert prompt.index("Q: question") < prompt.index("Q: second") < prompt.index("normal evidence")
    assert '<retrieval type="web" mode="search" trust="untrusted">' in prompt
    assert '<page id="url://1" title="Example">' in prompt
    assert "web snippet" in prompt
    assert "published" in prompt
    assert prepared.model_context.decode_output_text("<ref id=\"url://1\"/>") == (
        '<web url="https://example.test/page" title="Example" />'
    )


def test_duplicate_and_unverified_expanded_sources_fail_closed():
    source = _reference("child-1", "verified child passage")
    prepared = _prepare(
        [
            _reference(
                "merged-1",
                "rewritten parent context",
                content_rewritten=True,
                citation_sources=(source, source),
            ),
            _reference(
                "merged-2",
                "stale expanded context",
                content_rewritten=True,
            ),
        ]
    )

    assert "verified child passage" in prepared.messages[-1].content
    assert "rewritten parent context" not in prepared.messages[-1].content
    assert "stale expanded context" not in prepared.messages[-1].content
    assert prepared.messages[-1].content.count('id="chunk://1"') == 1


def test_disabled_citations_keep_private_source_handles_but_disallow_citation_prompt():
    prepared = _prepare(
        [_reference("chunk-1", "evidence")],
        citations_enabled=False,
    )

    assert "Source citations are disabled" in prepared.messages[0].content
    assert "Cite a knowledge chunk with exactly" not in prepared.messages[0].content
    assert '<chunk id="chunk://1"' in prepared.messages[-1].content
    assert prepared.model_context.decode_output_text("answer <ref id=\"chunk://1\"/>") == "answer "


def test_retrieval_subset_and_data_analysis_failure_notes_reach_model_prompt():
    prepared = _prepare(
        [_reference("chunk-1", "only shown passage")],
        truncation_candidates=17,
        data_analysis_failure=ChatDataAnalysisFailure(file_name="", reason=""),
    )

    prompt = prepared.messages[-1].content
    assert '<subset shown="1" candidates="17">' in prompt
    assert "top 1 of 17 candidate passages" in prompt
    assert 'analysis on "the tabular document" failed (SQL data analysis failed)' in prompt
    assert "Do not manually calculate or fabricate exact totals" in prompt


def test_missing_retrieval_bodies_get_fail_closed_message_and_no_match_path_is_unchanged():
    unavailable = _prepare(
        [_reference("", "unrenderable body", knowledge_id="", kb_id="")]
    )
    assert "Retrieved source bodies could not be verified" in unavailable.messages[-1].content
    assert "Do not cite or infer facts" in unavailable.messages[-1].content

    no_results = prepare_chat_references(
        ChatReferenceInput(
            messages=[Message(role="system", content="policy"), Message(role="user", content="hi")],
            merge_results=(),
            data_analysis_failure=ChatDataAnalysisFailure(file_name="table.csv", reason="timeout"),
        )
    )
    assert "Retrieved source bodies" not in no_results.messages[-1].content
    assert 'analysis on "table.csv" failed (timeout)' in no_results.messages[-1].content


def test_image_child_enrichment_and_context_image_source_note():
    passage = _reference(
        "d94b8296-4c88-4d3e-b28a-7e05674001e5",
        "Recognized text",
        chunk_type="image_ocr",
        image_info_json='[{"url":"resource://AbCdEfGhIjKlMnOpQrStUv","caption":"Page title","ocr_text":"Recognized text"}]',
    )
    prepared = _prepare(
        [passage],
        model_supports_vision=True,
        context_images=("data:image/png;base64,AAAA",),
        context_image_chunk_ids=("d94b8296-4c88-4d3e-b28a-7e05674001e5",),
        user_image_count=2,
    )

    prompt = prepared.messages[-1].content
    assert "![image](res://0001)" in prompt
    assert "**Image caption:** Page title" in prompt
    assert "**Image text (OCR):** Recognized text" not in prompt
    assert "Image 3: chunk chunk://1." in prompt


def test_regular_passage_images_only_receive_matching_caption_and_ocr():
    reference = _reference(
        "text-with-image",
        "Text ![figure](resource://image-1)",
        image_info_json='[{"url":"resource://image-1","caption":"Diagram","ocr_text":"A to B"},{"url":"resource://orphan","caption":"ignore"}]',
    )

    content = enriched_chat_passage(reference)

    assert content.count("![figure](resource://image-1)") == 1
    assert "**Image caption:** Diagram" in content
    assert "**Image text (OCR):** A to B" in content
    assert "ignore" not in content


def test_search_hit_adapter_reuses_hydrated_retrieval_fields():
    hit = SearchHit(
        id="chunk-from-search",
        passage=PassageSource(
            content="hydrated body",
            image_info_json='[{"url":"resource://img"}]',
        ),
        score=0.9,
        knowledge_id="doc-1",
        knowledge_base_id="kb-1",
        knowledge_title="Search Guide",
        chunk_type="text",
    )

    prepared = prepare_messages_with_search_results(
        [Message(role="system", content="policy"), Message(role="user", content="question")],
        [hit],
    )

    assert "hydrated body" in prepared.messages[-1].content
    assert 'title="Search Guide"' in prepared.messages[-1].content
