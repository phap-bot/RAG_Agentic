import pytest

from rag_agentic.application.neo4j_graph_writer import (
    Neo4jGraphWriter,
    build_node_rows,
    build_relation_rows,
)


class Result:
    def __init__(self, error=None):
        self.error = error
        self.consumed = False

    def consume(self):
        self.consumed = True
        if self.error:
            raise self.error


class Transaction:
    def __init__(self, *, fail_statement=0, failure=None, fail_on_consume=False):
        self.fail_statement = fail_statement
        self.failure = failure
        self.fail_on_consume = fail_on_consume
        self.calls = []
        self.results = []

    def run(self, query, **parameters):
        self.calls.append((query, parameters))
        failure = self.failure if len(self.calls) == self.fail_statement else None
        if failure and not self.fail_on_consume:
            raise failure
        result = Result(failure)
        self.results.append(result)
        return result


class Session:
    def __init__(self, transaction):
        self.transaction = transaction
        self.closed = False
        self.write_calls = 0

    def execute_write(self, work):
        self.write_calls += 1
        return work(self.transaction)

    def close(self):
        self.closed = True


class Driver:
    def __init__(self, session):
        self._session = session
        self.configurations = []

    def session(self, **configuration):
        self.configurations.append(configuration)
        return self._session


def _graph(reverse=False):
    nodes = [
        {"name": "z", "attributes": ["last"], "chunks": ["c2"]},
        {"name": "a", "attributes": ["first"], "chunks": ["c1"]},
        None,
    ]
    relations = [
        {"node1": "z", "node2": "a", "type": "R"},
        {"node1": "c", "node2": "b", "type": "R"},
        {"node1": "a", "node2": "z", "type": "R"},
        None,
    ]
    if reverse:
        nodes.reverse()
        relations.reverse()
    return {"node": nodes, "relation": relations}


def test_namespace_labels_follow_go_identity_convention():
    writer = Neo4jGraphWriter(None)
    assert writer.labels("kb-a-1", "doc-b-2") == [
        "ENTITYkb_a_1",
        "ENTITYdoc_b_2",
    ]
    assert writer.labels("", "") == []


def test_graph_rows_are_sorted_and_preserve_relationship_direction():
    labels = ["ENTITYkb", "ENTITYdoc"]
    nodes_a = build_node_rows(_graph(), labels, "doc")
    nodes_b = build_node_rows(_graph(reverse=True), labels, "doc")
    relations_a = build_relation_rows(_graph(), labels, "doc")
    relations_b = build_relation_rows(_graph(reverse=True), labels, "doc")

    assert nodes_a == nodes_b
    assert [row["name"] for row in nodes_a] == ["a", "z"]
    assert nodes_a[0] == {
        "name": "a",
        "knowledge_id": "doc",
        "props": {"attributes": ["first"]},
        "chunks": ["c1"],
        "labels": labels,
    }
    assert relations_a == relations_b
    assert [(row["source"], row["target"]) for row in relations_a] == [
        ("a", "z"),
        ("z", "a"),
        ("c", "b"),
    ]


def test_writer_uses_single_managed_transaction_and_consumes_both_results():
    transaction = Transaction()
    session = Session(transaction)
    driver = Driver(session)

    Neo4jGraphWriter(driver, database="weknora").add_graph(
        "kb-1", "doc-1", _graph()
    )

    assert session.write_calls == 1
    assert session.closed
    assert driver.configurations == [
        {"default_access_mode": "WRITE", "database": "weknora"}
    ]
    assert len(transaction.calls) == len(transaction.results) == 2
    node_query, node_parameters = transaction.calls[0]
    relation_query, relation_parameters = transaction.calls[1]
    assert "apoc.merge.node" in node_query
    assert "apoc.coll.union(node.chunks, row.chunks)" in node_query
    assert "ORDER BY first_name ASC, second_name ASC, row.type ASC" in relation_query
    assert [row["name"] for row in node_parameters["data"]] == ["a", "z"]
    assert [row["source"] for row in relation_parameters["data"]] == [
        "a",
        "z",
        "c",
    ]
    assert all(result.consumed for result in transaction.results)


@pytest.mark.parametrize("fail_on_consume", [False, True])
def test_writer_propagates_transaction_failures_and_always_closes(fail_on_consume):
    failure = RuntimeError("graph database unavailable")
    transaction = Transaction(
        fail_statement=2, failure=failure, fail_on_consume=fail_on_consume
    )
    session = Session(transaction)
    writer = Neo4jGraphWriter(Driver(session))

    with pytest.raises(RuntimeError, match="graph database unavailable") as caught:
        writer.add_graph("kb", "doc", _graph())

    assert caught.value is failure
    assert session.closed
    assert len(transaction.calls) == 2
    assert transaction.results[0].consumed


def test_writer_without_driver_is_a_go_compatible_noop(caplog):
    Neo4jGraphWriter(None).add_graph("kb", "doc", _graph())
    assert "Neo4j driver is not configured" in caplog.text
