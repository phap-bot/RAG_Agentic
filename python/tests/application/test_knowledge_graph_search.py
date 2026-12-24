from dataclasses import asdict
import json
import pytest

from rag_agentic.application.knowledge_graph_search import (
    GraphSearchBadRequestError,
    GraphSearchConflictError,
    GraphSearchEvidenceError,
    GraphSearchForbiddenError,
    GraphSearchRequest,
    GraphSearchUnavailableError,
    KnowledgeGraphSearchService,
    graph_search_public_id,
)
from rag_agentic.application.neo4j_graph_search import (
    GraphSearchCandidates,
    GraphSearchData,
    GraphSearchNode,
    GraphSearchRelation,
)
from rag_agentic.application.repository.graph_search import GraphSearchSourceChunk


class Authorization:
    def __init__(self, allowed=True):
        self.allowed = allowed
        self.calls = []

    def can_read(self, kb_id, tenant_id):
        self.calls.append((kb_id, tenant_id))
        return self.allowed


class GraphRepository:
    def __init__(self, candidates=None, error=None):
        self.candidates = candidates
        self.error = error
        self.calls = []

    def search_graph(self, kb_id, query):
        self.calls.append((kb_id, query))
        if self.error:
            raise self.error
        return self.candidates


class EvidenceRepository:
    def __init__(self, rows=(), error=None):
        self.rows = tuple(rows)
        self.error = error
        self.calls = []

    def get_graph_source_chunks(self, tenant_id, kb_id, ids):
        self.calls.append((tenant_id, kb_id, tuple(ids)))
        if self.error:
            raise self.error
        return self.rows


def _kb(**overrides):
    return {
        "id": "kb",
        "tenant_id": 7,
        "indexing_strategy": {"graph_enabled": True},
        "extract_config": {"enabled": True},
    } | overrides


def _source(
    identifier,
    document,
    *,
    tenant=7,
    kb="kb",
    content="source",
    content_truncated=False,
    title_truncated=False,
):
    return GraphSearchSourceChunk(
        id=identifier,
        knowledge_id=document,
        title=f"Title {document}",
        content=content,
        chunk_index=1,
        start_at=10,
        end_at=20,
        tenant_id=tenant,
        knowledge_base_id=kb,
        content_truncated=content_truncated,
        title_truncated=title_truncated,
    )


def _service(graph, evidence):
    graph_repository = GraphRepository(graph)
    evidence_repository = EvidenceRepository(evidence)
    return (
        KnowledgeGraphSearchService(graph_repository, evidence_repository),
        graph_repository,
        evidence_repository,
    )


def test_graph_search_exposes_stable_public_ids_and_only_valid_provenance():
    candidates = GraphSearchCandidates(
        GraphSearchData(
            nodes=(
                GraphSearchNode("physical-a1", "Acme", "doc1", ("c1",), ("attr1",)),
                GraphSearchNode("physical-b1", "Shanghai", "doc1", ("c1",)),
                GraphSearchNode("physical-a2", "Acme", "doc2", ("c2",), ("attr2",)),
                GraphSearchNode("physical-b2", "Shanghai", "doc2", ("c2",)),
                GraphSearchNode("physical-dead", "Acme", "deleted", ("missing",)),
            ),
            relations=(
                GraphSearchRelation("r1", "physical-a1", "physical-b1", "HEADQUARTERED_IN"),
                GraphSearchRelation("r1-duplicate", "physical-a1", "physical-b1", "HEADQUARTERED_IN"),
                GraphSearchRelation("r2", "physical-b1", "physical-a1", "RELATED_TO"),
                GraphSearchRelation("r3", "physical-a2", "physical-b2", "HAS_BRANCH_IN"),
                GraphSearchRelation("self", "physical-a1", "physical-a1", "SELF"),
                GraphSearchRelation("dead", "physical-dead", "physical-b1", "SECRET"),
                GraphSearchRelation("cross", "physical-a1", "physical-b2", "INVALID"),
                GraphSearchRelation("missing", "", "", "NAME_ONLY_IS_NOT_IDENTITY"),
            ),
        )
    )
    service, graph_repo, evidence_repo = _service(
        candidates, [_source("c1", "doc1"), _source("c2", "doc2")]
    )
    authorization = Authorization()

    result = service.search(
        _kb(), GraphSearchRequest("  Acme  "), authorization=authorization
    )

    assert len(result.entities) == 4
    assert len(result.relationships) == 4
    assert len(result.source_chunks) == 2
    assert not result.meta.truncated
    assert result.entities[0].id == graph_search_public_id("entity", "kb", "doc1", "Acme")
    assert result.entities[0].id != result.entities[2].id
    assert result.relationships[0].source_id == result.entities[0].id
    assert result.relationships[0].target_id == result.entities[1].id
    assert result.relationships[1].source_id == result.entities[1].id
    assert graph_repo.calls == [("kb", "Acme")]
    assert evidence_repo.calls[0][0:2] == (7, "kb")
    assert authorization.calls == [("kb", 7)]

    encoded = json.dumps(asdict(result), ensure_ascii=False)
    for secret in ("physical-", "SECRET", "INVALID", "NAME_ONLY", '"tenant_id"'):
        assert secret not in encoded
    # Backend element IDs may change after rebuilding the Neo4j index.
    changed = GraphSearchNode("new-element-id", "Acme", "doc1", ("c1",), ("attr1",))
    assert graph_search_public_id("entity", "kb", changed.knowledge_id, changed.name) == result.entities[0].id


def test_graph_search_query_trimming_matches_go_unicode_whitespace_table():
    service, graph_repository, _ = _service(GraphSearchCandidates(), ())

    service.search(
        _kb(), GraphSearchRequest("\u001cAcme\u001c"), authorization=Authorization()
    )

    assert graph_repository.calls == [("kb", "\u001cAcme\u001c")]


@pytest.mark.parametrize(
    "rows",
    [
        [_source("c1", "doc")],
        [_source("c1", "doc"), _source("c2", "other")],
        [_source("c1", "doc"), _source("c2", "doc", tenant=8)],
        [_source("c1", "doc"), _source("c2", "doc", kb="other")],
    ],
)
def test_every_chunk_must_be_live_in_same_document_before_entity_is_returned(rows):
    graph = GraphSearchCandidates(
        GraphSearchData(
            nodes=(
                GraphSearchNode(
                    "physical", "Secret", "doc", ("c1", "c2"), ("private attribute",)
                ),
            ),
            relations=(GraphSearchRelation("r", "physical", "physical", "SECRET"),),
        )
    )
    service, _, _ = _service(graph, rows)

    result = service.search(
        _kb(), GraphSearchRequest("Secret"), authorization=Authorization()
    )

    assert not result.entities
    assert not result.relationships
    assert not result.source_chunks


def test_graph_search_admission_precedes_backend_reads():
    candidates = GraphSearchCandidates()
    service, graph, evidence = _service(candidates, ())
    with pytest.raises(GraphSearchForbiddenError):
        service.search(
            _kb(), GraphSearchRequest("Acme"), authorization=Authorization(False)
        )
    with pytest.raises(GraphSearchForbiddenError):
        service.search(
            _kb(),
            GraphSearchRequest("Acme"),
            authorization=Authorization(),
            api_key_retrieve_allowed=False,
        )
    assert not graph.calls and not evidence.calls

    for disabled in (
        _kb(indexing_strategy={"graph_enabled": False}),
        _kb(extract_config={"enabled": False}),
    ):
        with pytest.raises(GraphSearchConflictError):
            service.search(
                disabled, GraphSearchRequest("Acme"), authorization=Authorization()
            )
    assert not graph.calls


@pytest.mark.parametrize(
    "graph_request",
    [
        GraphSearchRequest("  "),
        GraphSearchRequest("x" * 513),
        GraphSearchRequest("x", max_nodes=-1),
        GraphSearchRequest("x", max_nodes=101),
        GraphSearchRequest("x", max_relations=201),
        GraphSearchRequest("x", max_source_chunks=51),
        GraphSearchRequest("x", max_nodes=True),
    ],
)
def test_graph_search_rejects_invalid_request_without_backend_reads(graph_request):
    service, graph, evidence = _service(GraphSearchCandidates(), ())
    with pytest.raises(GraphSearchBadRequestError):
        service.search(_kb(), graph_request, authorization=Authorization())
    assert not graph.calls and not evidence.calls


def test_graph_search_clips_fields_respects_budgets_and_keeps_edges_dangling_free():
    nodes = tuple(
        GraphSearchNode(
            f"n{i}",
            f"Node {i}",
            "doc",
            (f"c{i}", f"c{i}"),
            ("屬" * 1001, *(f"a{index}" for index in range(21))),
        )
        for i in range(513)
    )
    graph = GraphSearchCandidates(
        GraphSearchData(
            nodes=nodes,
            relations=tuple(
                GraphSearchRelation(f"r{i}", "n0", "n1", f"REL{i}")
                for i in range(3)
            ),
        ),
        ("candidate_seeds", "candidate_relations"),
    )
    rows = tuple(_source(f"c{i}", "doc", content_truncated=i == 0) for i in range(512))
    service, _, evidence = _service(graph, rows)

    result = service.search(
        _kb(),
        GraphSearchRequest("Node", max_nodes=2, max_relations=1, max_source_chunks=2),
        authorization=Authorization(),
    )

    assert len(evidence.calls[0][2]) == 512
    assert len(result.entities) == 2
    assert len(result.source_chunks) == 2
    assert len(result.relationships) == 1
    assert result.entities[0].attributes[0] == "屬" * 1000
    assert result.relationships[0].source_id in {entity.id for entity in result.entities}
    assert result.relationships[0].target_id in {entity.id for entity in result.entities}
    assert result.meta.truncated
    for reason in (
        "candidate_seeds",
        "candidate_relations",
        "candidate_source_chunks",
        "max_nodes",
        "max_relations",
        "entity_fields",
        "source_fields",
    ):
        assert reason in result.meta.truncation_reasons


def test_graph_search_backend_and_evidence_failures_return_no_partial_results():
    service, _, _ = _service(None, ())
    with pytest.raises(GraphSearchUnavailableError):
        service.search(_kb(), GraphSearchRequest("Acme"), authorization=Authorization())

    service, _, _ = _service(None, (),)
    service._graph = GraphRepository(error=RuntimeError("backend password"))
    with pytest.raises(GraphSearchUnavailableError) as graph_error:
        service.search(_kb(), GraphSearchRequest("Acme"), authorization=Authorization())
    assert "password" not in str(graph_error.value)

    graph = GraphSearchCandidates(
        GraphSearchData(
            nodes=(GraphSearchNode("n", "Acme", "doc", ("c1",)),)
        )
    )
    service, _, _ = _service(graph, ())
    service._evidence = EvidenceRepository(error=RuntimeError("sql password"))
    with pytest.raises(GraphSearchEvidenceError) as evidence_error:
        service.search(_kb(), GraphSearchRequest("Acme"), authorization=Authorization())
    assert "password" not in str(evidence_error.value)
