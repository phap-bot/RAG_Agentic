from rag_agentic.application.chat_faq_answers import FAQAnswerPopulator, build_faq_answer_content
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class ChunkStore:
    def __init__(self, chunks=(), *, fail=False):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.fail = fail
        self.calls = []

    def fetch_chunks_by_ids(self, tenant_id, ids):
        self.calls.append((tenant_id, tuple(ids)))
        if self.fail:
            raise RuntimeError("database unavailable")
        return [self.chunks[item] for item in ids if item in self.chunks]


def chunk(identifier, metadata):
    return ChunkRecord(identifier, "doc", "stored question", chunk_type="faq", metadata_json=metadata)


def hit(identifier, content, *, chunk_type="faq"):
    return SearchHit(
        identifier,
        PassageSource(content, chunk_type=chunk_type),
        0.8,
        knowledge_id="doc",
        chunk_type=chunk_type,
    )


def test_populates_all_duplicate_faq_hits_from_metadata_in_one_batch():
    store = ChunkStore(
        [
            chunk(
                "faq",
                {
                    "standard_question": "  How do returns work?  ",
                    "answers": [" Returns within 30 days. ", "", "Returns within 30 days."],
                },
            )
        ]
    )
    results = (hit("faq", "search question"), hit("faq", "another question"), hit("text", "document", chunk_type="text"))

    populated = FAQAnswerPopulator(store).populate(12, results)

    expected = (
        "Q: How do returns work?\nAnswer:\n- Returns within 30 days."
        "\n- Returns within 30 days."
    )
    assert [result.passage.content for result in populated] == [expected, expected, "document"]
    assert store.calls == [(12, ("faq",))]
    assert results[0].passage.content == "search question"


def test_question_and_answer_sections_are_independently_optional():
    assert build_faq_answer_content({"standard_question": " Question ", "answers": []}) == "Q: Question"
    assert build_faq_answer_content({"standard_question": "", "answers": [" Answer "]}) == "Answer:\n- Answer"
    assert build_faq_answer_content({"standard_question": " ", "answers": [" "]}) == ""


def test_duplicate_answers_keep_go_metadata_order_and_multiplicity():
    assert build_faq_answer_content(
        {"standard_question": "Question", "answers": ["same", "same", "other"]}
    ) == "Q: Question\nAnswer:\n- same\n- same\n- other"


def test_faq_trim_uses_go_unicode_space_table():
    assert build_faq_answer_content(
        {"standard_question": " \u001cQuestion\u001c ", "answers": ["\u001cAnswer\u001c"]}
    ) == "Q: \u001cQuestion\u001c\nAnswer:\n- \u001cAnswer\u001c"


def test_invalid_metadata_or_missing_chunk_leaves_search_hit_unchanged():
    original = hit("faq", "question only")
    store = ChunkStore([chunk("faq", '{"standard_question": 123}')])

    populated = FAQAnswerPopulator(store).populate(4, [original])

    assert populated == (original,)


def test_fetch_error_fails_open_and_non_faq_skips_storage():
    faq = hit("faq", "question")
    store = ChunkStore(fail=True)
    assert FAQAnswerPopulator(store).populate(4, [faq]) == (faq,)

    no_faq = hit("text", "document", chunk_type="text")
    assert FAQAnswerPopulator(store).populate(4, [no_faq]) == (no_faq,)
    assert len(store.calls) == 1
