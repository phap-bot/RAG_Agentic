import pytest

from rag_agentic.application.neo4j_graph_search import (
    GRAPH_SEARCH_MAX_ROWS,
    GRAPH_SEARCH_MAX_SEEDS,
    GraphSearchCandidates,
    Neo4jGraphSearchRepository,
    decode_graph_search_projection,
    graph_search_cypher,
)


class Result:
    def __init__(self, records=(), error=None):
        self.records = records
        self.error = error

    def __iter__(self):
        for record in self.records:
            yield record
        if self.error:
            raise self.error


class Transaction:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def run(self, query, parameters=None, **keyword_parameters):
        parameters = dict(parameters or {}) | keyword_parameters
        self.calls.append((query, parameters))
        return self.results.pop(0)


class Session:
    def __init__(self, tx):
        self.tx = tx
        self.closed = False
        self.read_calls = 0

    def execute_read(self, work, *args):
        self.read_calls += 1
        return work(self.tx, *args)

    def close(self):
        self.closed = True


class Driver:
    def __init__(self, session):
        self.value = session
        self.configurations = []

    def session(self, **configuration):
        self.configurations.append(configuration)
        return self.value


def _node(node_id, name, document, chunks=(), attributes=()):
    return {
        "id": node_id,
        "name": name,
        "knowledge_id": document,
        "chunks": list(chunks),
        "attributes": list(attributes),
    }


def test_search_query_is_bounded_ranked_and_namespace_quoted():
    seeds, relations = graph_search_cypher("`ENTITY_kb``legacy`")

    assert "MATCH (n:`ENTITY_kb``legacy`)" in seeds
    assert "any(query IN $queries WHERE n.name CONTAINS query)" in seeds
    assert "CASE WHEN n.name IN $queries THEN 0 ELSE 1 END" in seeds
    assert "n.name, n.kg, elementId(n)" in seeds
    assert "LIMIT $probeLimit" in seeds
    assert "MATCH (n)-[r]- (m" not in relations
    assert "MATCH (n)-[r]-(m:`ENTITY_kb``legacy`)" in relations
    assert "WHERE NOT elementId(m) IN $seeds[0..seed_index]" in relations
    assert "ORDER BY seed_index, elementId(r)" in relations
    assert "elementId(startNode(r)) AS source_id" in relations


def test_search_graph_returns_ranked_seeds_and_one_hop_edges():
    transaction = Transaction(
        [
            Result(
                [
                    {"n": _node("a", "Acme", "doc-1", ("chunk-a",), ("Company",))},
                    {"n": _node("b", "Acme Labs", "doc-2", ("chunk-b",))},
                ]
            ),
            Result(
                [
                    {
                        "n": _node("a", "Acme", "doc-1", ("chunk-a",)),
                        "m": _node("c", "Boston", "doc-1", ("chunk-c",)),
                        "id": "r1",
                        "source_id": "a",
                        "target_id": "c",
                        "type": "LOCATED_IN",
                    },
                    {
                        # A reverse traversal preserves stored relationship direction.
                        "n": _node("b", "Acme Labs", "doc-2", ("chunk-b",)),
                        "m": _node("d", "Seattle", "doc-2", ("chunk-d",)),
                        "id": "r2",
                        "source_id": "d",
                        "target_id": "b",
                        "type": "BASED_IN",
                    },
                ]
            ),
        ]
    )
    session = Session(transaction)
    driver = Driver(session)

    result = Neo4jGraphSearchRepository(driver, database="graphs").search_graph(
        "kb-1", "Acme"
    )

    assert isinstance(result, GraphSearchCandidates)
    assert [node.id for node in result.graph.nodes] == ["a", "b", "c", "d"]
    assert [node.knowledge_id for node in result.graph.nodes] == [
        "doc-1",
        "doc-2",
        "doc-1",
        "doc-2",
    ]
    assert result.graph.relations[0].source_id == "a"
    assert result.graph.relations[0].target_id == "c"
    assert result.graph.relations[1].source_id == "d"
    assert result.graph.relations[1].target_id == "b"
    assert transaction.calls[0][1] == {"queries": ["Acme"], "probeLimit": 101}
    assert transaction.calls[1][1] == {
        "seeds": ["a", "b"],
        "probeLimit": GRAPH_SEARCH_MAX_ROWS + 1,
    }
    assert "ENTITYkb_1" in transaction.calls[0][0]
    assert session.read_calls == 1 and session.closed
    assert driver.configurations == [
        {"default_access_mode": "READ", "database": "graphs"}
    ]


def test_search_graph_marks_candidate_caps_without_returning_probe_rows():
    seeds = Result(
        {"n": _node(str(i), f"Entity {i}", f"doc-{i}")}
        for i in range(GRAPH_SEARCH_MAX_SEEDS + 1)
    )
    relations = Result(
        {
            "n": _node("0", "Entity 0", "doc-0"),
            "m": _node(f"neighbor-{i}", f"Neighbor {i}", "doc"),
            "id": f"rel-{i}",
            "source_id": "0",
            "target_id": f"neighbor-{i}",
            "type": "RELATED_TO",
        }
        for i in range(GRAPH_SEARCH_MAX_ROWS + 1)
    )
    transaction = Transaction([seeds, relations])
    repository = Neo4jGraphSearchRepository(Driver(Session(transaction)))

    result = repository.search_graph("kb", "Entity")

    assert result is not None
    assert len(result.graph.nodes) == GRAPH_SEARCH_MAX_SEEDS + GRAPH_SEARCH_MAX_ROWS
    assert len(result.graph.relations) == GRAPH_SEARCH_MAX_ROWS
    assert result.truncation_reasons == (
        "candidate_seeds",
        "candidate_relations",
    )


def test_search_graph_handles_empty_candidates_and_disabled_storage():
    tx = Transaction([Result([])])
    result = Neo4jGraphSearchRepository(Driver(Session(tx))).search_graph(
        "kb", "No match"
    )
    assert result == GraphSearchCandidates()
    assert len(tx.calls) == 1
    assert Neo4jGraphSearchRepository(None).search_graph("kb", "Acme") is None


def test_search_graph_terms_uses_one_bounded_seed_query_for_all_terms():
    tx = Transaction([Result([])])
    repository = Neo4jGraphSearchRepository(Driver(Session(tx)))

    result = repository.search_graph_terms("kb", ("Acme", "Boston", "Acme"))

    assert result is not None and result.graph.nodes == ()
    assert tx.calls[0][1] == {"queries": ["Acme", "Boston"], "probeLimit": 101}


@pytest.mark.parametrize("namespace", ["", "`bad`"])
def test_search_graph_requires_and_safely_quotes_namespace(namespace):
    repository = Neo4jGraphSearchRepository(Driver(Session(Transaction([]))))
    if not namespace:
        with pytest.raises(ValueError, match="requires a knowledge base"):
            repository.search_graph(namespace, "x")
    else:
        transaction = Transaction([Result([])])
        result = Neo4jGraphSearchRepository(Driver(Session(transaction))).search_graph(
            namespace, "x"
        )
        assert result == GraphSearchCandidates()
        assert "ENTITY`bad`" not in transaction.calls[0][0]
        assert "`ENTITY``bad```" in transaction.calls[0][0]


def test_projection_decoder_rejects_invalid_identity_and_properties():
    with pytest.raises(ValueError, match="graph node has no id"):
        decode_graph_search_projection({"name": "Acme", "knowledge_id": "doc"})
    with pytest.raises(ValueError, match="invalid graph node chunks item"):
        decode_graph_search_projection(
            {"id": "a", "name": "Acme", "knowledge_id": "doc", "chunks": [7]}
        )


def test_result_stream_error_discards_partial_candidate_graph():
    failure = RuntimeError("Bolt stream ended early")
    tx = Transaction([Result([{"n": _node("a", "Acme", "doc")}], failure)])
    session = Session(tx)
    repository = Neo4jGraphSearchRepository(Driver(session))

    with pytest.raises(RuntimeError, match="Bolt stream ended early"):
        repository.search_graph("kb", "Acme")
    assert session.closed
