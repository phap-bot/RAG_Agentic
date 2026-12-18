"""Neo4j persistence adapter for extracted knowledge graphs.

Ports ``internal/application/repository/retriever/neo4j/repository.go``. The
driver is injected through its small synchronous API so this module stays
independent from a particular driver version and is easy to test offline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any, Protocol


logger = logging.getLogger(__name__)

_IMPORT_NODES_QUERY = """
UNWIND $data AS row
WITH row ORDER BY row.name ASC, row.knowledge_id ASC
CALL apoc.merge.node(row.labels, {name: row.name, kg: row.knowledge_id}, row.props, {}) YIELD node
SET node.chunks = apoc.coll.union(node.chunks, row.chunks)
RETURN distinct 'done' AS result
"""

_IMPORT_RELATIONSHIPS_QUERY = """
UNWIND $data AS row
WITH row,
     CASE WHEN row.source <= row.target THEN row.source ELSE row.target END AS first_name,
     CASE WHEN row.source <= row.target THEN row.source_labels ELSE row.target_labels END AS first_labels,
     CASE WHEN row.source <= row.target THEN row.target ELSE row.source END AS second_name,
     CASE WHEN row.source <= row.target THEN row.target_labels ELSE row.source_labels END AS second_labels
ORDER BY first_name ASC, second_name ASC, row.type ASC
CALL apoc.merge.node(
    first_labels, {name: first_name, kg: row.knowledge_id}, {}, {}
) YIELD node AS first_node
CALL apoc.merge.node(
    second_labels, {name: second_name, kg: row.knowledge_id}, {}, {}
) YIELD node AS second_node
WITH row, first_name, first_node, second_node,
     CASE WHEN row.source = first_name THEN first_node ELSE second_node END AS source,
     CASE WHEN row.target = first_name THEN first_node ELSE second_node END AS target
CALL apoc.merge.relationship(source, row.type, {}, row.attributes, target) YIELD rel
RETURN distinct 'done'
"""


class Neo4jResult(Protocol):
    def consume(self) -> Any: ...


class Neo4jTransaction(Protocol):
    def run(self, query: str, **parameters: Any) -> Neo4jResult: ...


class Neo4jSession(Protocol):
    def execute_write(self, transaction_function: Any) -> Any: ...

    def close(self) -> Any: ...


class Neo4jDriver(Protocol):
    def session(self, **configuration: Any) -> Neo4jSession: ...


class Neo4jGraphWriter:
    """Persist one extracted graph in one retryable Neo4j write transaction.

    ``driver`` may be an official synchronous Neo4j ``Driver``. When graph
    storage is disabled, pass ``None`` and writes become Go-compatible no-ops.
    """

    def __init__(
        self,
        driver: Neo4jDriver | None,
        *,
        node_prefix: str = "ENTITY",
        database: str | None = None,
    ) -> None:
        self._driver = driver
        self._node_prefix = node_prefix
        self._database = database

    def labels(self, knowledge_base_id: str, knowledge_id: str) -> list[str]:
        """Create scope labels matching Go's ENTITY + namespace convention."""
        return [
            self._node_prefix + identity.replace("-", "_")
            for identity in (knowledge_base_id, knowledge_id)
            if identity
        ]

    def add_graph(
        self,
        knowledge_base_id: str,
        knowledge_id: str,
        graph: Mapping[str, Any],
    ) -> None:
        if self._driver is None:
            logger.warning("graph write skipped: Neo4j driver is not configured")
            return

        labels = self.labels(knowledge_base_id, knowledge_id)
        node_rows = build_node_rows(graph, labels, knowledge_id)
        relation_rows = build_relation_rows(graph, labels, knowledge_id)
        session_options: dict[str, Any] = {"default_access_mode": "WRITE"}
        if self._database:
            session_options["database"] = self._database
        session = self._driver.session(**session_options)
        try:

            def write(transaction: Neo4jTransaction) -> None:
                _run_and_consume(transaction, _IMPORT_NODES_QUERY, node_rows)
                _run_and_consume(
                    transaction, _IMPORT_RELATIONSHIPS_QUERY, relation_rows
                )

            # Preserve Neo4j transient error types so the driver's managed
            # transaction can retry deadlocks before the task retries its LLM.
            session.execute_write(write)
        finally:
            try:
                session.close()
            except Exception:
                # Go's deferred Session.Close result is intentionally ignored.
                logger.debug("Neo4j session close failed", exc_info=True)


def build_node_rows(
    graph: Mapping[str, Any], labels: Sequence[str], knowledge_id: str
) -> list[dict[str, Any]]:
    """Build deterministic APOC node upsert rows from neutral graph output."""
    rows: list[dict[str, Any]] = []
    for node in graph.get("node", ()) or ():
        if not isinstance(node, Mapping):
            continue
        rows.append(
            {
                "name": _string(node.get("name")),
                "knowledge_id": knowledge_id,
                "props": {"attributes": _string_list(node.get("attributes"))},
                "chunks": _string_list(node.get("chunks")),
                "labels": list(labels),
            }
        )
    rows.sort(key=lambda row: (row["name"], row["knowledge_id"]))
    return rows


def build_relation_rows(
    graph: Mapping[str, Any], labels: Sequence[str], knowledge_id: str
) -> list[dict[str, Any]]:
    """Sort relationship upserts by the node lock order used in the Cypher."""
    rows: list[dict[str, Any]] = []
    for relation in graph.get("relation", ()) or ():
        if not isinstance(relation, Mapping):
            continue
        rows.append(
            {
                "source": _string(relation.get("node1")),
                "target": _string(relation.get("node2")),
                "knowledge_id": knowledge_id,
                "type": _string(relation.get("type")),
                "source_labels": list(labels),
                "target_labels": list(labels),
                "attributes": {},
            }
        )
    rows.sort(
        key=lambda row: (
            min(row["source"], row["target"]),
            max(row["source"], row["target"]),
            row["type"],
            row["source"],
            row["target"],
        )
    )
    return rows


def _run_and_consume(
    transaction: Neo4jTransaction, query: str, rows: Sequence[Mapping[str, Any]]
) -> None:
    result = transaction.run(query, data=list(rows))
    result.consume()


def _string(value: Any) -> str:
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (Mapping, list, tuple)):
        return str(value)
    return str(value)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        return []
    return [_string(item) for item in value]


__all__ = [
    "Neo4jDriver",
    "Neo4jGraphWriter",
    "build_node_rows",
    "build_relation_rows",
]
