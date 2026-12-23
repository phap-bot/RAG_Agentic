from rag_agentic.agent.knowledge_graph_tool import (
    MAX_GRAPH_CHUNKS_PER_KB,
    MAX_GRAPH_RELATIONS,
    QueryKnowledgeGraphToolSet,
    graph_search_terms,
)
from rag_agentic.application.knowledge_graph_search import (
    GraphSearchMeta,
    PublicGraphEntity,
    PublicGraphRelationship,
    PublicGraphSearchResult,
    PublicGraphSourceChunk,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_access import (
    KnowledgeSearchAuthorizationContext,
    SearchCaller,
)
from rag_agentic.application.knowledge_search_service import (
    KnowledgeSearchResult,
    SearchHit,
)
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.rerank_passage import PassageSource


class _KnowledgeBases:
    def __init__(self, rows):
        self.rows = rows

    def get_knowledge_base(self, knowledge_base_id):
        return self.rows.get(knowledge_base_id)


class _Authorization:
    def can_read(self, _knowledge_base_id, _owner_tenant_id):
        return True


class _GraphSearch:
    def __init__(self, results=None, failures=()):
        self.results = results or {}
        self.failures = set(failures)
        self.calls = []

    def search(self, _knowledge_base, request, *, authorization):
        self.calls.append((request.query, authorization))
        if request.query in self.failures:
            raise RuntimeError("graph backend detail")
        return self.results.get(request.query, _empty_graph_result())


class _TextSearch:
    def __init__(self, results=None, failures=()):
        self.results = results or {}
        self.failures = set(failures)
        self.calls = []

    def search(self, tenant_id, knowledge_base_id, params, *, authorization_context):
        self.calls.append((tenant_id, knowledge_base_id, params, authorization_context))
        if knowledge_base_id in self.failures:
            raise RuntimeError("text backend detail")
        return KnowledgeSearchResult(tuple(self.results.get(knowledge_base_id, ())))


def _empty_graph_result():
    return PublicGraphSearchResult(
        knowledge_base_id="kb-1",
        query="",
        entities=(),
        relationships=(),
        source_chunks=(),
        meta=GraphSearchMeta(False, (), 100, 200, 50),
    )


def _kb(knowledge_base_id):
    return {
        "id": knowledge_base_id,
        "tenant_id": 7,
        "indexing_strategy": {"graph_enabled": True},
        "extract_config": {
            "enabled": True,
            "nodes": [{"name": "Company"}, {"name": "Company"}, {"name": "Person"}],
            "relations": [{"type": "owns"}, {"type": "owns"}],
        },
    }


def _source(chunk_id, knowledge_id="doc-1", title="Company records"):
    return PublicGraphSourceChunk(
        id=chunk_id,
        knowledge_id=knowledge_id,
        title=title,
        content=f"evidence {chunk_id}",
        chunk_index=1,
        start_at=0,
        end_at=10,
        content_truncated=False,
        title_truncated=False,
    )


def _graph_result(query, *, relation=True, source_count=1, kb_id="kb-1"):
    chunks = tuple(_source(f"{kb_id}-c-{index}") for index in range(source_count))
    entities = (
        PublicGraphEntity("company", "Acme", "doc-1", (), tuple(item.id for item in chunks)),
        PublicGraphEntity("person", "Ada", "doc-1", (), tuple(item.id for item in chunks)),
    )
    relations = (
        (PublicGraphRelationship("r1", "company", "person", "owns", (chunks[0].id,)),)
        if relation and chunks else ()
    )
    return PublicGraphSearchResult(
        knowledge_base_id=kb_id,
        query=query,
        entities=entities,
        relationships=relations,
        source_chunks=chunks,
        meta=GraphSearchMeta(False, (), 100, 200, 50),
    )


def _text_hit(knowledge_base_id, chunk_id, content, score):
    return SearchHit(
        id=chunk_id,
        passage=PassageSource(content),
        score=score,
        knowledge_id="doc-1",
        knowledge_base_id=knowledge_base_id,
        knowledge_title="Text records",
        chunk_index=4,
        chunk_type="text",
        match_type=0,
    )


def _tool(graph, text, *, targets=None, rows=None, scope=None):
    auth = KnowledgeSearchAuthorizationContext(SearchCaller(7, "user-7"))
    return QueryKnowledgeGraphToolSet(
        _KnowledgeBases(rows or {"kb-1": _kb("kb-1"), "kb-2": _kb("kb-2")}),
        graph,
        text,
        _Authorization(),
        auth,
        search_targets=targets,
        graph_evidence_scope=scope,
    )


def _execute(tool_set, arguments):
    return tool_set.handlers["query_knowledge_graph"].execute_with_context(
        arguments, ToolCallContext("graph-call", 0)
    )


def test_graph_search_terms_preserve_case_and_bound_specific_terms():
    terms, dropped = graph_search_terms(
        "docker kubernetes scheduler container image registry cluster pod node volume secret ingress"
    )
    assert terms == [
        "docker kubernetes scheduler container image registry cluster pod node volume secret ingress",
        "kubernetes", "container", "scheduler", "registry", "cluster", "ingress", "docker",
    ]
    assert dropped == 5


def test_tool_deduplicates_kbs_keeps_graph_first_and_adds_ranked_text_results():
    graph = _GraphSearch({"Acme": _graph_result("Acme")})
    text = _TextSearch({"kb-1": [
        _text_hit("kb-1", "text-low", "less relevant", 0.2),
        _text_hit("kb-1", "text-high", "more relevant", 0.9),
        _text_hit("kb-1", "kb-1-c-0", "duplicate graph source", 0.99),
    ]})
    tool_set = _tool(graph, text, targets=[KnowledgeSearchTarget("kb-1", 7)])
    result = _execute(tool_set, {
        "knowledge_base_ids": ["kb-1", "kb-1"],
        "query": "Acme",
    })

    assert result.success
    assert len(graph.calls) == 1
    assert len(text.calls) == 1
    assert [item["chunk_id"] for item in result.data["results"]] == [
        "kb-1-c-0", "text-high", "text-low",
    ]
    assert result.data["relations"] == [{"source": "Acme", "type": "owns", "target": "Ada"}]
    assert result.data["graph_configs"] == {
        "kb-1": {"nodes": ["Company", "Person"], "relations": ["owns"]}
    }
    assert "graph_query_results" == result.data["display_type"]


def test_tool_enforces_scope_and_fails_closed_for_tag_scoped_graph_sources():
    graph = _GraphSearch({"Acme": _graph_result("Acme")})
    text = _TextSearch()
    targets = [KnowledgeSearchTarget("kb-1", 7, tag_ids=("tag-private",))]
    tool_set = _tool(graph, text, targets=targets)
    outside = _execute(tool_set, {"knowledge_base_ids": ["kb-2"], "query": "Acme"})
    assert not outside.success
    assert not graph.calls
    assert not text.calls

    result = _execute(tool_set, {"knowledge_base_ids": ["kb-1"], "query": "Acme"})
    assert result.success
    assert result.data["results"] == []
    assert result.data["relations"] == []
    assert len(text.calls) == 1
    assert text.calls[0][2].tag_ids == ("tag-private",)


def test_tool_reports_partial_failure_and_still_returns_other_source_results():
    graph = _GraphSearch({"Acme": _graph_result("Acme")}, failures={"Acme"})
    text = _TextSearch({"kb-1": [_text_hit("kb-1", "text-1", "text still available", 0.8)]})
    result = _execute(
        _tool(graph, text, targets=[KnowledgeSearchTarget("kb-1", 7)]),
        {"knowledge_base_ids": ["kb-1"], "query": "Acme"},
    )

    assert result.success
    assert "graph query failed" in result.output
    assert [item["chunk_id"] for item in result.data["results"]] == ["text-1"]


def test_tool_displays_ten_graph_chunks_per_kb_and_marks_relation_cap():
    relations = tuple(
        PublicGraphRelationship(f"r{i}", "company", "person", f"owns-{i}", ("kb-1-c-0",))
        for i in range(MAX_GRAPH_RELATIONS + 2)
    )
    found = _graph_result("Acme", relation=False, source_count=MAX_GRAPH_CHUNKS_PER_KB + 3)
    found = PublicGraphSearchResult(
        found.knowledge_base_id, found.query, found.entities, relations, found.source_chunks,
        GraphSearchMeta(False, (), 100, 200, 50),
    )
    graph = _GraphSearch({"Acme": found})
    result = _execute(
        _tool(graph, _TextSearch(), targets=[KnowledgeSearchTarget("kb-1", 7)]),
        {"knowledge_base_ids": ["kb-1"], "query": "Acme"},
    )

    assert result.success
    assert len(result.data["results"]) == MAX_GRAPH_CHUNKS_PER_KB
    assert len(result.data["relations"]) == MAX_GRAPH_RELATIONS
    assert result.data["relations_total"] == MAX_GRAPH_RELATIONS + 2
    assert result.data["relations_omitted"] == 2
    assert result.data["graph_chunks_total"] == MAX_GRAPH_CHUNKS_PER_KB + 3
    assert result.data["graph_chunks_omitted"] == 3
    assert "Truncated" in result.output
