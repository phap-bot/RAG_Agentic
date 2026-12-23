"""Bounded Neo4j candidate search for the knowledge graph.

Ports Go ``Neo4jRepository.SearchGraph``. This layer returns internal graph
identities only; callers must validate chunk provenance before exposing data.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import logging
from typing import Any, Protocol


logger = logging.getLogger(__name__)

GRAPH_SEARCH_MAX_SEEDS = 100
GRAPH_SEARCH_MAX_ROWS = 512
GRAPH_SEARCH_TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True, slots=True)
class GraphSearchNode:
    id: str
    name: str
    knowledge_id: str
    chunks: tuple[str, ...] = ()
    attributes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphSearchRelation:
    id: str
    source_id: str
    target_id: str
    type: str


@dataclass(frozen=True, slots=True)
class GraphSearchData:
    nodes: tuple[GraphSearchNode, ...] = ()
    relations: tuple[GraphSearchRelation, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphSearchCandidates:
    graph: GraphSearchData = field(default_factory=GraphSearchData)
    truncation_reasons: tuple[str, ...] = ()


class Neo4jRecord(Protocol):
    def __getitem__(self, key: str) -> Any: ...


class Neo4jResult(Protocol):
    def __iter__(self) -> Iterator[Neo4jRecord]: ...


class Neo4jTransaction(Protocol):
    def run(
        self,
        query: str,
        parameters: Mapping[str, Any] | None = None,
        **keyword_parameters: Any,
    ) -> Neo4jResult: ...


class Neo4jReadSession(Protocol):
    def execute_read(self, transaction_function: Any) -> Any: ...

    def close(self) -> Any: ...


class Neo4jDriver(Protocol):
    def session(self, **configuration: Any) -> Neo4jReadSession: ...


class Neo4jGraphSearchRepository:
    """Rank text-matched seeds and return their bounded one-hop evidence."""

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

    def labels(self, knowledge_base_id: str) -> tuple[str, ...]:
        if not knowledge_base_id:
            raise ValueError("graph search requires a knowledge base")
        return (self._node_prefix + knowledge_base_id.replace("-", "_"),)

    def search_graph(
        self, knowledge_base_id: str, query: str
    ) -> GraphSearchCandidates | None:
        """Return bounded candidate graph, or ``None`` if storage is disabled."""
        return self.search_graph_terms(knowledge_base_id, (query,))

    def search_graph_terms(
        self, knowledge_base_id: str, queries: Sequence[str]
    ) -> GraphSearchCandidates | None:
        """Search all terms as one bounded seed set and one graph request."""
        normalized_queries = tuple(dict.fromkeys(query.strip() for query in queries if query.strip()))
        if not normalized_queries:
            raise ValueError("graph search requires at least one query term")
        if self._driver is None:
            return None
        label = _quoted_label(self.labels(knowledge_base_id)[0])
        options: dict[str, Any] = {"default_access_mode": "READ"}
        if self._database:
            options["database"] = self._database
        session = self._driver.session(**options)
        try:
            return session.execute_read(
                _with_transaction_timeout(self._read_candidates),
                label,
                normalized_queries,
            )
        finally:
            try:
                session.close()
            except Exception:
                logger.warning("failed to close graph-search session", exc_info=True)

    @staticmethod
    def _read_candidates(
        transaction: Neo4jTransaction, label: str, queries: Sequence[str]
    ) -> GraphSearchCandidates:
        seeds_query, relations_query = graph_search_cypher(label)
        seed_result = transaction.run(
            seeds_query,
            {
                "queries": list(queries),
                "probeLimit": GRAPH_SEARCH_MAX_SEEDS + 1,
            },
        )
        nodes: list[GraphSearchNode] = []
        seen_ids: set[str] = set()
        seed_ids: list[str] = []
        truncation: list[str] = []
        for record in seed_result:
            if len(seed_ids) >= GRAPH_SEARCH_MAX_SEEDS:
                truncation.append("candidate_seeds")
                continue
            node = decode_graph_search_projection(record["n"])
            seed_ids.append(node.id)
            seen_ids.add(node.id)
            nodes.append(node)
        if not seed_ids:
            return GraphSearchCandidates(GraphSearchData(tuple(nodes), ()), tuple(truncation))

        relation_result = transaction.run(
            relations_query,
            {
                "seeds": seed_ids,
                "probeLimit": GRAPH_SEARCH_MAX_ROWS + 1,
            },
        )
        relations: list[GraphSearchRelation] = []
        rows = 0
        for record in relation_result:
            if rows >= GRAPH_SEARCH_MAX_ROWS:
                truncation.append("candidate_relations")
                continue
            rows += 1
            for alias in ("n", "m"):
                node = decode_graph_search_projection(record[alias])
                if node.id not in seen_ids:
                    nodes.append(node)
                    seen_ids.add(node.id)
            relation = GraphSearchRelation(
                id=_required_string(record, "id"),
                source_id=_required_string(record, "source_id"),
                target_id=_required_string(record, "target_id"),
                type=_required_string(record, "type"),
            )
            if (
                relation.source_id not in seen_ids
                or relation.target_id not in seen_ids
            ):
                raise ValueError("graph relationship has an unreturned endpoint")
            relations.append(relation)
        return GraphSearchCandidates(
            GraphSearchData(tuple(nodes), tuple(relations)), tuple(truncation)
        )


def graph_search_cypher(label: str) -> tuple[str, str]:
    """Build the two bounded candidate queries for an already quoted label."""
    projection_n = graph_search_projection("n")
    projection_m = graph_search_projection("m")
    seeds = f"""
MATCH (n:{label})
WHERE any(query IN $queries WHERE n.name CONTAINS query)
WITH n ORDER BY CASE WHEN n.name IN $queries THEN 0 ELSE 1 END,
    size(n.name), n.name, n.kg, elementId(n)
LIMIT $probeLimit
RETURN {projection_n} AS n
"""
    relations = f"""
UNWIND range(0, size($seeds) - 1) AS seed_index
MATCH (n:{label}) WHERE elementId(n) = $seeds[seed_index]
MATCH (n)-[r]-(m:{label})
WHERE NOT elementId(m) IN $seeds[0..seed_index]
WITH n, r, m, seed_index ORDER BY seed_index, elementId(r)
LIMIT $probeLimit
RETURN {projection_n} AS n, {projection_m} AS m,
    elementId(r) AS id, elementId(startNode(r)) AS source_id,
    elementId(endNode(r)) AS target_id, substring(type(r), 0, 129) AS type
"""
    return seeds, relations


def graph_search_projection(alias: str) -> str:
    """Project bounded internal fields before crossing the Bolt boundary."""
    return (
        f"{alias} {{ id: elementId({alias}), "
        f"name: substring({alias}.name, 0, 513), "
        f"knowledge_id: substring({alias}.kg, 0, 129), "
        f"chunks: [c IN {alias}.chunks[..513] | substring(c, 0, 129)], "
        f"attributes: [a IN {alias}.attributes[..21] | substring(a, 0, 1001)] }}"
    )


def decode_graph_search_projection(value: Any) -> GraphSearchNode:
    if not isinstance(value, Mapping):
        raise ValueError("invalid graph node projection")
    node_id = _required_mapping_string(value, "id")
    name = _required_mapping_string(value, "name")
    knowledge_id = _required_mapping_string(value, "knowledge_id")
    chunks = _string_sequence(value.get("chunks"), "chunks")
    attributes = _string_sequence(value.get("attributes"), "attributes")
    return GraphSearchNode(node_id, name, knowledge_id, chunks, attributes)


def _with_transaction_timeout(function: Any) -> Any:
    """Apply the official driver's managed-read timeout when its extra exists."""
    try:
        from neo4j import unit_of_work
    except ImportError:
        # Adapter unit tests and graph-disabled deployments don't require the
        # optional driver; production installs it through the ``graph`` extra.
        return function
    return unit_of_work(timeout=GRAPH_SEARCH_TIMEOUT_SECONDS)(function)


def _quoted_label(label: str) -> str:
    return "`" + label.replace("`", "``") + "`"


def _required_string(record: Neo4jRecord, key: str) -> str:
    try:
        value = record[key]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"graph relationship has no {key}") from exc
    if not isinstance(value, str) or not value:
        raise ValueError(f"graph relationship has invalid {key}")
    return value


def _required_mapping_string(value: Mapping[str, Any], key: str) -> str:
    field = value.get(key)
    if not isinstance(field, str) or not field:
        raise ValueError(f"graph node has no {key}")
    return field


def _string_sequence(value: Any, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, str | bytes):
        raise ValueError(f"invalid graph node {name}")
    if any(not isinstance(item, str) for item in value):
        raise ValueError(f"invalid graph node {name} item")
    return tuple(value)


__all__ = [
    "GRAPH_SEARCH_MAX_ROWS",
    "GRAPH_SEARCH_MAX_SEEDS",
    "GRAPH_SEARCH_TIMEOUT_SECONDS",
    "GraphSearchCandidates",
    "GraphSearchData",
    "GraphSearchNode",
    "GraphSearchRelation",
    "Neo4jGraphSearchRepository",
    "decode_graph_search_projection",
    "graph_search_cypher",
]
