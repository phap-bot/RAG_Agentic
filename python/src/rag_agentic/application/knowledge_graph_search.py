"""Authorize graph search and validate every returned source before exposure.

This ports Go ``GraphSearchService``. Neo4j candidates are untrusted until the
SQL evidence query confirms every chunk is still live in the same document.
Physical graph IDs are never copied into the public result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Protocol

from rag_agentic.application.neo4j_graph_search import (
    GraphSearchCandidates,
)
from rag_agentic.application.repository.graph_search import (
    GRAPH_SEARCH_MAX_EVIDENCE,
    GraphSearchSourceChunk,
)
from rag_agentic.application.search_text import _trim_go_space

logger = logging.getLogger(__name__)

GRAPH_SEARCH_MAX_NAME_RUNES = 512
GRAPH_SEARCH_MAX_ATTRIBUTES = 20
GRAPH_SEARCH_MAX_ATTRIBUTE_RUNES = 1000
GRAPH_SEARCH_MAX_RELATION_RUNES = 128


class GraphSearchAuthorization(Protocol):
    def can_read(self, knowledge_base_id: str, owner_tenant_id: int) -> bool: ...


class GraphSearchRepository(Protocol):
    def search_graph(
        self, knowledge_base_id: str, query: str
    ) -> GraphSearchCandidates | None: ...

    def search_graph_terms(
        self, knowledge_base_id: str, queries: Sequence[str]
    ) -> GraphSearchCandidates | None: ...


class GraphSearchEvidenceRepository(Protocol):
    def get_graph_source_chunks(
        self, tenant_id: int, knowledge_base_id: str, ids: Sequence[str]
    ) -> Sequence[GraphSearchSourceChunk]: ...


class GraphSearchError(RuntimeError):
    """Base class for safe graph-search application failures."""


class GraphSearchForbiddenError(PermissionError):
    """The caller has no read grant or retrieve capability for this KB."""


class GraphSearchBadRequestError(ValueError):
    """The query or caller-supplied result budgets are invalid."""


class GraphSearchConflictError(RuntimeError):
    """The selected knowledge base has no enabled graph index."""


class GraphSearchUnavailableError(GraphSearchError):
    """The graph store is unavailable or not configured."""


class GraphSearchEvidenceError(GraphSearchError):
    """Live source validation failed; no partial graph is returned."""


@dataclass(frozen=True, slots=True)
class GraphSearchRequest:
    query: str
    max_nodes: int = 0
    max_relations: int = 0
    max_source_chunks: int = 0
    query_terms: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PublicGraphEntity:
    id: str
    name: str
    knowledge_id: str
    attributes: tuple[str, ...]
    source_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PublicGraphRelationship:
    id: str
    source_id: str
    target_id: str
    type: str
    source_chunk_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GraphSearchMeta:
    truncated: bool
    truncation_reasons: tuple[str, ...]
    max_nodes: int
    max_relations: int
    max_source_chunks: int


@dataclass(frozen=True, slots=True)
class PublicGraphSourceChunk:
    id: str
    knowledge_id: str
    title: str
    content: str
    chunk_index: int
    start_at: int
    end_at: int
    content_truncated: bool
    title_truncated: bool


@dataclass(frozen=True, slots=True)
class PublicGraphSearchResult:
    knowledge_base_id: str
    query: str
    entities: tuple[PublicGraphEntity, ...]
    relationships: tuple[PublicGraphRelationship, ...]
    source_chunks: tuple[PublicGraphSourceChunk, ...]
    meta: GraphSearchMeta


class KnowledgeGraphSearchService:
    """Run one authorized graph search with document-level provenance gates."""

    def __init__(
        self,
        graph_repository: GraphSearchRepository,
        evidence_repository: GraphSearchEvidenceRepository,
    ) -> None:
        self._graph = graph_repository
        self._evidence = evidence_repository

    def search(
        self,
        knowledge_base: Mapping[str, Any] | None,
        request: GraphSearchRequest,
        *,
        authorization: GraphSearchAuthorization,
        api_key_retrieve_allowed: bool | None = None,
    ) -> PublicGraphSearchResult:
        """Return only authorized, live, and bounded graph entities/evidence.

        ``api_key_retrieve_allowed`` is ``None`` for non-API-key calls. API-key
        middleware must pass whether the retrieve capability was granted.
        """
        if knowledge_base is None:
            raise GraphSearchForbiddenError(
                "An explicit read grant for this knowledge base is required"
            )
        knowledge_base_id = _required_string(knowledge_base, "id")
        tenant_id = _positive_integer(knowledge_base, "tenant_id")
        if not authorization.can_read(knowledge_base_id, tenant_id):
            raise GraphSearchForbiddenError(
                "An explicit read grant for this knowledge base is required"
            )
        if api_key_retrieve_allowed is False:
            raise GraphSearchForbiddenError(
                "The API key requires retrieve capability"
            )

        normalized = normalize_graph_search_request(request)
        if not _graph_is_enabled(knowledge_base):
            raise GraphSearchConflictError(
                "Knowledge graph is not enabled for this knowledge base"
            )
        try:
            search_terms = normalized.query_terms or (normalized.query,)
            search_terms_method = getattr(self._graph, "search_graph_terms", None)
            if search_terms_method is None:
                candidates = self._graph.search_graph(knowledge_base_id, normalized.query)
            else:
                candidates = search_terms_method(knowledge_base_id, search_terms)
        except Exception as exc:
            logger.warning(
                "graph candidate search failed kb_id=%s",
                knowledge_base_id,
                exc_info=True,
            )
            raise GraphSearchUnavailableError(
                "Knowledge graph query is temporarily unavailable"
            ) from exc
        if candidates is None or candidates.graph is None:
            raise GraphSearchUnavailableError(
                "Knowledge graph backend is not configured"
            )
        return self._validate_and_project(
            knowledge_base_id, tenant_id, normalized, candidates
        )

    def _validate_and_project(
        self,
        knowledge_base_id: str,
        tenant_id: int,
        request: GraphSearchRequest,
        candidates: GraphSearchCandidates,
    ) -> PublicGraphSearchResult:
        reasons: list[str] = []

        def mark(reason: str) -> None:
            if reason not in reasons:
                reasons.append(reason)

        for reason in candidates.truncation_reasons:
            mark(reason)

        source_ids: list[str] = []
        wanted: set[str] = set()
        eligible: dict[str, tuple[str, ...]] = {}
        for node in candidates.graph.nodes:
            if (
                not node.id
                or not node.name
                or not node.knowledge_id
                or not node.chunks
            ):
                continue
            if (
                len(node.name) > GRAPH_SEARCH_MAX_NAME_RUNES
                or _byte_length(node.knowledge_id) > 128
                or len(node.chunks) > GRAPH_SEARCH_MAX_EVIDENCE
            ):
                mark("entity_fields")
                continue

            chunk_ids: list[str] = []
            additional: list[str] = []
            valid = True
            for chunk_id in node.chunks:
                if not chunk_id or _byte_length(chunk_id) > 128:
                    valid = False
                    mark("entity_fields")
                    break
                if chunk_id not in chunk_ids:
                    chunk_ids.append(chunk_id)
                    if chunk_id not in wanted:
                        additional.append(chunk_id)
            if not valid:
                continue
            if len(source_ids) + len(additional) > GRAPH_SEARCH_MAX_EVIDENCE:
                mark("candidate_source_chunks")
                continue
            for chunk_id in additional:
                wanted.add(chunk_id)
                source_ids.append(chunk_id)
            eligible[node.id] = tuple(sorted(chunk_ids))

        sources: dict[str, GraphSearchSourceChunk] = {}
        if source_ids:
            try:
                rows = self._evidence.get_graph_source_chunks(
                    tenant_id, knowledge_base_id, source_ids
                )
            except Exception as exc:
                logger.warning(
                    "graph source validation failed kb_id=%s",
                    knowledge_base_id,
                    exc_info=True,
                )
                raise GraphSearchEvidenceError(
                    "Failed to validate graph source chunks"
                ) from exc
            for row in rows:
                if (
                    row.id in wanted
                    and row.tenant_id == tenant_id
                    and row.knowledge_base_id == knowledge_base_id
                ):
                    sources[row.id] = row

        entities: list[PublicGraphEntity] = []
        entity_by_physical_id: dict[str, PublicGraphEntity] = {}
        public_ids: set[str] = set()
        returned_sources: set[str] = set()
        source_chunks: list[PublicGraphSourceChunk] = []
        for node in candidates.graph.nodes:
            chunk_ids = eligible.get(node.id)
            if chunk_ids is None:
                continue
            valid = True
            extra = 0
            for chunk_id in chunk_ids:
                source = sources.get(chunk_id)
                if source is None or source.knowledge_id != node.knowledge_id:
                    valid = False
                    break
                if chunk_id not in returned_sources:
                    extra += 1
            if not valid:
                continue

            public_id = graph_search_public_id(
                "entity", knowledge_base_id, node.knowledge_id, node.name
            )
            if public_id in public_ids:
                continue
            if len(entities) >= request.max_nodes:
                mark("max_nodes")
                continue
            if len(source_chunks) + extra > request.max_source_chunks:
                mark("max_source_chunks")
                continue

            attributes: list[str] = []
            for index, attribute in enumerate(node.attributes):
                if index == GRAPH_SEARCH_MAX_ATTRIBUTES:
                    mark("entity_fields")
                    break
                if len(attribute) > GRAPH_SEARCH_MAX_ATTRIBUTE_RUNES:
                    attribute = attribute[:GRAPH_SEARCH_MAX_ATTRIBUTE_RUNES]
                    mark("entity_fields")
                attributes.append(attribute)
            entity = PublicGraphEntity(
                id=public_id,
                name=node.name,
                knowledge_id=node.knowledge_id,
                attributes=tuple(attributes),
                source_chunk_ids=chunk_ids,
            )
            entity_by_physical_id[node.id] = entity
            public_ids.add(public_id)
            entities.append(entity)
            for chunk_id in chunk_ids:
                if chunk_id not in returned_sources:
                    source = sources[chunk_id]
                    source_chunks.append(_public_source(source))
                    returned_sources.add(chunk_id)
                    if source.content_truncated or source.title_truncated:
                        mark("source_fields")

        relationships: list[PublicGraphRelationship] = []
        seen_relations: set[str] = set()
        for relation in candidates.graph.relations:
            source = entity_by_physical_id.get(relation.source_id)
            target = entity_by_physical_id.get(relation.target_id)
            if (
                source is None
                or target is None
                or source.knowledge_id != target.knowledge_id
                or not relation.type
            ):
                continue
            if len(relation.type) > GRAPH_SEARCH_MAX_RELATION_RUNES:
                mark("relation_fields")
                continue
            relation_id = graph_search_public_id(
                "relation", source.id, target.id, relation.type
            )
            if relation_id in seen_relations:
                continue
            seen_relations.add(relation_id)
            if len(relationships) >= request.max_relations:
                mark("max_relations")
                continue
            relation_source_ids = tuple(
                sorted(set(source.source_chunk_ids) | set(target.source_chunk_ids))
            )
            relationships.append(
                PublicGraphRelationship(
                    id=relation_id,
                    source_id=source.id,
                    target_id=target.id,
                    type=relation.type,
                    source_chunk_ids=relation_source_ids,
                )
            )

        return PublicGraphSearchResult(
            knowledge_base_id=knowledge_base_id,
            query=request.query,
            entities=tuple(entities),
            relationships=tuple(relationships),
            source_chunks=tuple(source_chunks),
            meta=GraphSearchMeta(
                truncated=bool(reasons),
                truncation_reasons=tuple(reasons),
                max_nodes=request.max_nodes,
                max_relations=request.max_relations,
                max_source_chunks=request.max_source_chunks,
            ),
        )


def normalize_graph_search_request(request: GraphSearchRequest) -> GraphSearchRequest:
    query = _trim_go_space(request.query)
    try:
        query.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise GraphSearchBadRequestError(
            f"query must contain 1 to {GRAPH_SEARCH_MAX_NAME_RUNES} characters"
        ) from exc
    if not query or len(query) > GRAPH_SEARCH_MAX_NAME_RUNES:
        raise GraphSearchBadRequestError(
            f"query must contain 1 to {GRAPH_SEARCH_MAX_NAME_RUNES} characters"
        )

    if not isinstance(request.query_terms, tuple) or len(request.query_terms) > 8:
        raise GraphSearchBadRequestError("query_terms must contain at most 8 terms")
    query_terms: list[str] = []
    for term in request.query_terms:
        if not isinstance(term, str) or not term.strip() or len(term) > GRAPH_SEARCH_MAX_NAME_RUNES:
            raise GraphSearchBadRequestError("query_terms must contain valid bounded strings")
        if term not in query_terms:
            query_terms.append(term)

    limits: list[tuple[str, int, int, int]] = [
        ("max_nodes", request.max_nodes, 50, 100),
        ("max_relations", request.max_relations, 100, 200),
        ("max_source_chunks", request.max_source_chunks, 20, 50),
    ]
    normalized: dict[str, int] = {}
    for name, value, default, maximum in limits:
        if type(value) is not int or value < 0 or value > maximum:
            raise GraphSearchBadRequestError(
                f"{name} must be between 1 and {maximum}, or 0 for the default"
            )
        normalized[name] = default if value == 0 else value
    return GraphSearchRequest(query=query, query_terms=tuple(query_terms), **normalized)


def graph_search_public_id(*parts: str) -> str:
    """Stable public identity; never exposes Neo4j element IDs."""
    encoded = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    encoded = (
        encoded.replace("&", r"\u0026")
        .replace("<", r"\u003c")
        .replace(">", r"\u003e")
        .replace("\u2028", r"\u2028")
        .replace("\u2029", r"\u2029")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _graph_is_enabled(knowledge_base: Mapping[str, Any]) -> bool:
    indexing = _mapping(knowledge_base.get("indexing_strategy"))
    extraction = _mapping(knowledge_base.get("extract_config"))
    return (
        indexing.get("graph_enabled") is True
        and extraction.get("enabled") is True
    )


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, bytes | str):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return {}


def _required_string(value: Mapping[str, Any], key: str) -> str:
    item = value.get(key)
    if not isinstance(item, str) or not item:
        raise GraphSearchForbiddenError(
            "An explicit read grant for this knowledge base is required"
        )
    return item


def _positive_integer(value: Mapping[str, Any], key: str) -> int:
    item = value.get(key)
    if type(item) is not int or item <= 0:
        raise GraphSearchForbiddenError(
            "An explicit read grant for this knowledge base is required"
        )
    return item


def _byte_length(value: str) -> int:
    return len(value.encode("utf-8"))


def _public_source(source: GraphSearchSourceChunk) -> PublicGraphSourceChunk:
    """Drop tenant/KB internals from the JSON-safe returned chunk projection."""
    return PublicGraphSourceChunk(
        id=source.id,
        knowledge_id=source.knowledge_id,
        title=source.title,
        content=source.content,
        chunk_index=source.chunk_index,
        start_at=source.start_at,
        end_at=source.end_at,
        content_truncated=source.content_truncated,
        title_truncated=source.title_truncated,
    )


__all__ = [
    "GraphSearchAuthorization",
    "GraphSearchBadRequestError",
    "GraphSearchConflictError",
    "GraphSearchError",
    "GraphSearchEvidenceError",
    "GraphSearchForbiddenError",
    "GraphSearchMeta",
    "GraphSearchRequest",
    "GraphSearchUnavailableError",
    "KnowledgeGraphSearchService",
    "PublicGraphEntity",
    "PublicGraphRelationship",
    "PublicGraphSourceChunk",
    "PublicGraphSearchResult",
    "graph_search_public_id",
    "normalize_graph_search_request",
]
