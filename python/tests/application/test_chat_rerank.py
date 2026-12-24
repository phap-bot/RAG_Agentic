from rag_agentic.application.chat_manage import ChatManage, RetrievalTruncation
from rag_agentic.application.chat_pipeline import EventManager, ERR_SEARCH_NOTHING
from rag_agentic.application.chat_rerank import ChatRerankPlugin
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_contracts import DocumentInfo, RankResult
from rag_agentic.models.rerank_passage import PassageSource


class Reranker:
    def __init__(self, scores=None, error=None):
        self.scores = scores or []
        self.error = error
        self.queries = []

    def rerank(self, query, documents, *, cancellation_event=None):
        self.queries.append((query, documents))
        if self.error:
            raise self.error
        return [
            RankResult(index, DocumentInfo(documents[index]), score)
            for index, score in self.scores
        ]


class ModelService:
    def __init__(self, model=None, error=None):
        self.model = model
        self.error = error
        self.calls = []

    def get_rerank_model(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        if self.error:
            raise self.error
        return self.model


def hit(identifier, score=0.4, *, knowledge_base_id="", chunk_metadata_json=None):
    return SearchHit(
        identifier,
        PassageSource(
            f"content {identifier}", chunk_metadata_json=chunk_metadata_json
        ),
        score,
        knowledge_base_id=knowledge_base_id,
    )


def test_registers_for_rerank_and_skips_empty_query_with_diagnostics():
    manager = EventManager()
    plugin = ChatRerankPlugin(manager, ModelService())
    chat = ChatManage(search_result=[hit("one")], rerank_model_id="model")
    assert manager.trigger(None, "chunk_rerank", chat) is None
    assert chat.rerank_diagnostics.outcome == "no_query"
    assert chat.search_result == [hit("one")]
    assert plugin.activation_events() == ["chunk_rerank"]


def test_missing_model_degrades_to_search_order_and_records_reason():
    service = ModelService(error=LookupError("model missing"))
    chat = ChatManage(
        tenant_id=3,
        rewrite_query="question",
        rerank_model_id="gone",
        search_result=[hit("one"), hit("two")],
    )
    called = []
    assert ChatRerankPlugin(None, service).on_event(
        None, "chunk_rerank", chat, lambda: called.append(True)
    ) is None
    assert service.calls == [(3, "gone")]
    assert chat.rerank_diagnostics.outcome == "model_unavailable"
    assert chat.search_result == [hit("one"), hit("two")]
    assert called == [True]


def test_success_writes_rerank_results_and_records_candidate_cut():
    model = Reranker(scores=[(1, 0.95), (0, 0.4)])
    chat = ChatManage(
        tenant_id=9,
        rewrite_query="question",
        rerank_model_id="ranker",
        rerank_top_k=1,
        rerank_threshold=0.5,
        search_result=[hit("first"), hit("second")],
    )
    error = ChatRerankPlugin(None, ModelService(model)).on_event(
        None, "chunk_rerank", chat, lambda: None
    )
    assert error is None
    assert [row.id for row in chat.rerank_result] == ["second"]
    assert abs(chat.rerank_result[0].score - 0.79) < 1e-9
    assert chat.rerank_diagnostics.outcome == "ok"
    assert chat.truncation == RetrievalTruncation("rerank", 2)


def test_model_error_falls_back_to_search_results_without_short_circuit():
    model = Reranker(error=RuntimeError("provider down"))
    chat = ChatManage(
        rewrite_query="question",
        rerank_model_id="ranker",
        search_result=[hit("first"), hit("second")],
    )
    called = []
    error = ChatRerankPlugin(None, ModelService(model)).on_event(
        None, "chunk_rerank", chat, lambda: called.append(True)
    )
    assert error is None
    assert chat.rerank_diagnostics.outcome == "model_error"
    assert [row.id for row in chat.search_result] == ["first", "second"]
    assert called == [True]


def test_empty_results_short_circuit_only_after_model_success():
    model = Reranker(scores=[])
    chat = ChatManage(
        rewrite_query="question",
        rerank_model_id="ranker",
        rerank_threshold=0.99,
        search_result=[hit("first"), hit("second")],
    )
    error = ChatRerankPlugin(None, ModelService(model)).on_event(
        None, "chunk_rerank", chat, lambda: None
    )
    assert error is ERR_SEARCH_NOTHING
    assert chat.rerank_diagnostics.outcome == "all_below_threshold"


def test_no_candidates_continues_without_calling_model():
    service = ModelService(Reranker())
    chat = ChatManage(rewrite_query="question", rerank_model_id="ranker")
    assert ChatRerankPlugin(None, service).on_event(
        None, "chunk_rerank", chat, lambda: None
    ) is None
    assert service.calls == []
    assert chat.rerank_diagnostics.outcome == "no_candidates"


def test_disabled_generated_questions_are_removed_only_for_document_kbs():
    class KnowledgeBases:
        def __init__(self):
            self.calls = []

        def get_knowledge_bases_by_ids_only(self, knowledge_base_ids):
            self.calls.append(tuple(knowledge_base_ids))
            return (
                {"id": "docs-off", "type": "document", "question_generation_config": None},
                {
                    "id": "docs-on",
                    "type": "document",
                    "question_generation_config": {"enabled": True},
                },
                {"id": "faq", "type": "faq", "question_generation_config": None},
            )

    metadata = '{"generated_questions":[{"id":"q1","question":"generated question"}]}'
    model = Reranker(scores=[(0, 0.9), (1, 0.8), (2, 0.7)])
    knowledge_bases = KnowledgeBases()
    chat = ChatManage(
        rewrite_query="question",
        rerank_model_id="ranker",
        rerank_top_k=3,
        search_result=[
            hit("disabled", knowledge_base_id="docs-off", chunk_metadata_json=metadata),
            hit("enabled", knowledge_base_id="docs-on", chunk_metadata_json=metadata),
            hit("faq-question", knowledge_base_id="faq", chunk_metadata_json=metadata),
        ],
    )

    assert ChatRerankPlugin(
        None, ModelService(model), knowledge_base_reader=knowledge_bases
    ).on_event(None, "chunk_rerank", chat, lambda: None) is None

    assert knowledge_bases.calls == [("docs-off", "docs-on", "faq")]
    passages = model.queries[0][1]
    assert "generated question" not in passages[0]
    assert "generated question" in passages[1]
    assert "generated question" in passages[2]


def test_generated_question_config_lookup_failure_keeps_passages_unchanged():
    class UnavailableKnowledgeBases:
        def get_knowledge_bases_by_ids_only(self, _knowledge_base_ids):
            raise RuntimeError("knowledge base store unavailable")

    model = Reranker(scores=[(0, 0.9)])
    chat = ChatManage(
        rewrite_query="question",
        rerank_model_id="ranker",
        search_result=[
            hit(
                "candidate",
                knowledge_base_id="docs",
                chunk_metadata_json=(
                    '{"generated_questions":[{"id":"q1","question":"generated question"}]}'
                ),
            )
        ],
    )

    assert ChatRerankPlugin(
        None,
        ModelService(model),
        knowledge_base_reader=UnavailableKnowledgeBases(),
    ).on_event(None, "chunk_rerank", chat, lambda: None) is None
    assert "generated question" in model.queries[0][1][0]
