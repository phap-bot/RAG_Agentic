from dataclasses import replace
from threading import Event

from rag_agentic.agent.search_knowledge_tool import (
    SearchKnowledgeToolSet,
    TOOL_SEARCH_KNOWLEDGE,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_service import KnowledgeSearchResult, SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class KnowledgeBases:
    def __init__(self, records):
        self.records = records
        self.calls = []

    def get_knowledge_base(self, knowledge_base_id):
        self.calls.append(knowledge_base_id)
        return self.records.get(knowledge_base_id)


class KnowledgeSearch:
    def __init__(self, results=None, errors=None):
        self.results = results or {}
        self.errors = errors or {}
        self.calls = []

    def search(self, tenant_id, knowledge_base_id, params, **kwargs):
        self.calls.append((tenant_id, knowledge_base_id, params, kwargs))
        if knowledge_base_id in self.errors:
            raise self.errors[knowledge_base_id]
        return KnowledgeSearchResult(tuple(self.results.get(knowledge_base_id, ())))


def _hit(chunk_id, kb_id, content="Relevant text", score=0.8):
    return SearchHit(
        id=chunk_id,
        passage=PassageSource(content, knowledge_title=f"Title {kb_id}"),
        score=score,
        knowledge_id=f"doc-{kb_id}",
        chunk_index=2,
        knowledge_title=f"Title {kb_id}",
        knowledge_filename=f"{kb_id}.md",
        knowledge_base_id=kb_id,
    )


def _tool(records=None, results=None, errors=None, targets=None):
    bases = KnowledgeBases(records or {})
    search = KnowledgeSearch(results, errors)
    scope = KnowledgeSearchAuthorizationContext(SearchCaller(tenant_id=9, user_id="user"))
    tool_set = SearchKnowledgeToolSet(
        bases,
        search,
        scope,
        search_targets=targets,
    )
    return tool_set, bases, search


def test_search_knowledge_uses_hybrid_by_default_and_formats_agent_result():
    target = KnowledgeSearchTarget("kb-1", 3, knowledge_ids=("doc-kb-1",), tag_ids=("tag-1",))
    tool_set, _, search = _tool(
        results={"kb-1": [_hit("chunk-1", "kb-1", "Acme evidence here")]},
        targets=[target],
    )

    result = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "  Acme evidence  "},
        type("Context", (), {"cancellation_event": None})(),
    )

    assert result.success
    assert result.data["mode"] == "hybrid"
    assert result.data["results"][0]["chunk_id"] == "chunk-1"
    assert result.data["results"][0]["match_snippet"].lower().find("acme") >= 0
    tenant_id, kb_id, params, kwargs = search.calls[0]
    assert (tenant_id, kb_id) == (3, "kb-1")
    assert params.query_text == "Acme evidence"
    assert params.knowledge_ids == ("doc-kb-1",)
    assert params.tag_ids == ("tag-1",)
    assert kwargs["model_tenant_id"] == 9
    assert params.rerank.enabled is True


def test_search_knowledge_preserves_source_metadata_and_matched_images():
    target = KnowledgeSearchTarget("kb-1", 3)
    hit = replace(
        _hit("chunk-1", "kb-1", "Acme evidence here"),
        source_locators=({"page": 4, "heading": "Design"},),
        matched_images=({"url": "https://cdn.example/image.png", "caption": "Diagram"},),
    )
    tool_set, _, _ = _tool(
        records={"kb-1": {"id": "kb-1", "type": "document"}},
        results={"kb-1": [hit]},
        targets=[target],
    )

    result = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "Acme evidence"},
        type("Context", (), {"cancellation_event": None})(),
    )

    row = result.data["results"][0]
    assert row["knowledge_base_type"] == "document"
    assert row["knowledge_filename"] == "kb-1.md"
    assert row["source_locators"] == [{"page": 4, "heading": "Design"}]
    assert row["images"] == [{"url": "https://cdn.example/image.png", "caption": "Diagram"}]


def test_search_knowledge_falls_back_from_keyword_for_faq_kb():
    target = KnowledgeSearchTarget("faq-kb", 4)
    tool_set, _, search = _tool(
        records={"faq-kb": {"id": "faq-kb", "type": "faq", "indexing_strategy": {"vector_enabled": True}}},
        results={"faq-kb": [_hit("faq-1", "faq-kb")]},
        targets=[target],
    )

    result = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "exact error", "mode": "KEYWORD"},
        type("Context", (), {"cancellation_event": None})(),
    )

    assert result.success
    assert search.calls[0][2].disable_vector_match is False
    assert search.calls[0][2].disable_keywords_match is True
    assert result.data["mode_fallbacks"] == [
        {"knowledge_base_id": "faq-kb", "mode": "semantic", "reason": "FAQ bases are indexed for semantic search only"}
    ]


def test_search_knowledge_rejects_out_of_scope_ids_without_searching():
    tool_set, _, search = _tool(targets=[KnowledgeSearchTarget("allowed", 1)])

    result = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "Acme", "knowledge_base_ids": ["invented"]},
        type("Context", (), {"cancellation_event": None})(),
    )

    assert not result.success
    assert "outside the authorized search scope" in result.error
    assert not search.calls


def test_search_knowledge_reports_partial_failure_and_all_failure_distinctly():
    tool_set, _, _ = _tool(
        results={"good": [_hit("chunk-good", "good")]},
        errors={"bad": RuntimeError("backend unavailable")},
        targets=[KnowledgeSearchTarget("good", 1), KnowledgeSearchTarget("bad", 1)],
    )

    partial = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "answer"}, type("Context", (), {"cancellation_event": None})()
    )
    assert partial.success
    assert partial.data["count"] == 1
    assert "backend unavailable" in partial.data["partial_failures"][0]

    all_failed_set, _, _ = _tool(
        errors={"bad": RuntimeError("offline")},
        targets=[KnowledgeSearchTarget("bad", 1)],
    )
    failed = all_failed_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "answer"}, type("Context", (), {"cancellation_event": None})()
    )
    assert not failed.success
    assert "not evidence that they lack the answer" in failed.error


def test_search_knowledge_skips_graph_only_bases_and_rejects_invalid_limits():
    tool_set, _, search = _tool(
        records={"graph": {"id": "graph", "indexing_strategy": {"graph_enabled": True}}},
        targets=[KnowledgeSearchTarget("graph", 1)],
    )

    no_index = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "Acme"}, type("Context", (), {"cancellation_event": None})()
    )
    invalid = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "Acme", "limit": True}, type("Context", (), {"cancellation_event": None})()
    )

    assert not no_index.success
    assert "has a chunk index" in no_index.error
    assert not search.calls
    assert not invalid.success
    assert "limit must be" in invalid.error


def test_search_knowledge_honors_target_threshold_override_and_output_budget():
    target = KnowledgeSearchTarget("kb", 1, disable_recall_thresholds=True)
    tool_set, _, search = _tool(
        results={"kb": [_hit("first", "kb", "A" * 400), replace(_hit("second", "kb", "B" * 400, 0.7), chunk_index=3)]},
        targets=[target],
    )
    context = type("Context", (), {"cancellation_event": None, "output_budget": 200})()

    result = tool_set.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context(
        {"query": "answer", "limit": 2}, context
    )

    assert search.calls[0][2].vector_threshold == 0
    assert search.calls[0][2].keyword_threshold == 0
    assert result.data["count"] == 1
    assert result.data["omitted_for_budget"] == 1


def test_search_knowledge_definitions_follow_scope_and_cancellation():
    empty, _, _ = _tool(targets=[])
    scoped, _, search = _tool(targets=[KnowledgeSearchTarget("kb", 1)])
    context = type("Context", (), {"cancellation_event": Event()})()
    context.cancellation_event.set()

    cancelled = scoped.handlers[TOOL_SEARCH_KNOWLEDGE].execute_with_context({"query": "x"}, context)

    assert empty.definitions == [] and empty.handlers == {}
    assert len(scoped.definitions) == 1
    assert not cancelled.success and cancelled.error == "knowledge search cancelled"
    assert not search.calls
