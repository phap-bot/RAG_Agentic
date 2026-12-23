"""Agent-facing knowledge-graph query over the graph and retrieval services.

This ports Go ``QueryKnowledgeGraphTool`` orchestration. Graph evidence is
expected to come from ``KnowledgeGraphSearchService``, which validates source
chunks before exposing them. Hybrid text retrieval stays behind the existing
``KnowledgeSearchService`` boundary.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any, Protocol

import jieba

from rag_agentic.application.knowledge_graph_search import (
    GraphSearchAuthorization,
    GraphSearchRequest,
    KnowledgeGraphSearchService,
    PublicGraphEntity,
    PublicGraphSourceChunk,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget, SearchParams
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool


logger = logging.getLogger(__name__)

TOOL_QUERY_KNOWLEDGE_GRAPH = "query_knowledge_graph"
MAX_KNOWLEDGE_BASES = 10
MAX_QUERY_TERMS = 8
MAX_GRAPH_CHUNKS_PER_KB = 10
MAX_GRAPH_RELATIONS = 30
_GRAPH_NODE_BUDGET = 100
_GRAPH_RELATION_BUDGET = 200
_GRAPH_SOURCE_BUDGET = 50
_TERM_SEPARATORS = re.compile(r"[\s,，;；:：?？!！。、()（）\[\]【】{}\"'“”‘’]+")
_TERM_STOPWORDS = frozenset(
    "the and or of to in on for with is are was be do does did an at by it its as "
    "from that this what how why when which who can if 什么 怎么 如何 哪些 是否 可以 一个 我们 你们".split()
)
_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "knowledge_base_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Array of authorized kb://N knowledge base handles to query",
        },
        "query": {"type": "string", "description": "Entity name or relationship question"},
    },
    "required": ["knowledge_base_ids", "query"],
    "additionalProperties": False,
}
_DESCRIPTION = (
    "Query graph-enabled knowledge bases for entity relationships and their source chunks, "
    "then include complementary text-search results. Use search_knowledge for ordinary retrieval. "
    "Read a returned chunk with read_document when more context is needed."
)


class KnowledgeBaseLookup(Protocol):
    def get_knowledge_base(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...


class GraphEvidenceScope(Protocol):
    def allows(self, knowledge_base_id: str, knowledge_id: str) -> bool: ...


@dataclass
class _KnowledgeBaseResult:
    knowledge_base_id: str
    graph_chunks: list[PublicGraphSourceChunk] = field(default_factory=list)
    text_results: list[Any] = field(default_factory=list)
    entities: dict[str, PublicGraphEntity] = field(default_factory=dict)
    relations: dict[tuple[str, str, str], tuple[str, str, str]] = field(default_factory=dict)
    graph_config: dict[str, list[str]] = field(default_factory=lambda: {"nodes": [], "relations": []})
    truncation_reasons: set[str] = field(default_factory=set)
    graph_enabled: bool = False
    skip_text: bool = False
    graph_failed: str = ""
    text_failed: str = ""


def graph_search_terms(query: str) -> tuple[list[str], int]:
    """Keep the full query and up to seven stable, case-preserving entity terms."""
    query = query.strip()
    if not query:
        return [], 0
    tokens: list[str] = []
    for query_field in _TERM_SEPARATORS.split(query):
        if not query_field:
            continue
        words = jieba.cut_for_search(query_field, HMM=True) if _contains_han(query_field) else (query_field,)
        for word in words:
            word = word.strip()
            if len(word) >= 2 and word.casefold() not in _TERM_STOPWORDS:
                tokens.append(word)
    seen = {query}
    candidates: list[str] = []
    for token in tokens:
        if token not in seen:
            seen.add(token)
            candidates.append(token)
    candidates.sort(key=lambda item: (-len(item), item))
    terms = [query, *candidates[: MAX_QUERY_TERMS - 1]]
    return terms, len(candidates) - (MAX_QUERY_TERMS - 1)


def _contains_han(value: str) -> bool:
    return any("\u3400" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff" for char in value)


class QueryKnowledgeGraphToolSet:
    """Bind graph-query definitions and a tenant-scoped handler for one turn.

    ``search_targets=None`` preserves endpoint use without an agent scope.
    Passing an empty sequence is an enforced empty scope and fails closed.
    ``graph_evidence_scope`` is required when a target contains tag restrictions;
    otherwise graph source documents are filtered by the target's document IDs.
    """

    def __init__(
        self,
        knowledge_bases: KnowledgeBaseLookup,
        graph_search: KnowledgeGraphSearchService,
        text_search: KnowledgeSearchService,
        graph_authorization: GraphSearchAuthorization,
        authorization_context: KnowledgeSearchAuthorizationContext,
        *,
        search_targets: Sequence[KnowledgeSearchTarget] | None = None,
        graph_evidence_scope: GraphEvidenceScope | None = None,
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._graph_search = graph_search
        self._text_search = text_search
        self._graph_authorization = graph_authorization
        self._authorization_context = authorization_context
        self._targets = None if search_targets is None else tuple(search_targets)
        self._graph_evidence_scope = graph_evidence_scope
        self._tool = QueryKnowledgeGraphTool(self)
        self.definitions = [Tool(
            type="function",
            function=FunctionDef(TOOL_QUERY_KNOWLEDGE_GRAPH, _DESCRIPTION, _TOOL_PARAMETERS),
        )] if search_targets is None or search_targets else []
        self.handlers = (
            {TOOL_QUERY_KNOWLEDGE_GRAPH: _QueryKnowledgeGraphHandler(self._tool)}
            if self.definitions else {}
        )


class QueryKnowledgeGraphTool:
    def __init__(self, tool_set: QueryKnowledgeGraphToolSet) -> None:
        self._set = tool_set

    def execute(self, arguments: Mapping[str, Any]) -> ToolResult:
        raw_ids = arguments.get("knowledge_base_ids")
        query = arguments.get("query")
        if not isinstance(raw_ids, list) or any(not isinstance(item, str) for item in raw_ids):
            return ToolResult(success=False, error="knowledge_base_ids is required and must be a non-empty array")
        if not raw_ids:
            return ToolResult(success=False, error="knowledge_base_ids is required and must be a non-empty array")
        if len(raw_ids) > MAX_KNOWLEDGE_BASES:
            return ToolResult(success=False, error="knowledge_base_ids must contain at most 10 KB IDs")
        if not isinstance(query, str) or query == "":
            return ToolResult(success=False, error="query is required")
        if self._set._targets is not None:
            allowed = {target.knowledge_base_id for target in self._set._targets}
            outside = next((item for item in raw_ids if item not in allowed), None)
            if outside is not None:
                return ToolResult(success=False, error=f"knowledge base {outside} is outside the authorized search scope")

        knowledge_base_ids = list(dict.fromkeys(raw_ids))
        terms, terms_dropped = graph_search_terms(query)
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(knowledge_base_ids))) as executor:
                futures = {
                    knowledge_base_id: executor.submit(self._query_knowledge_base, knowledge_base_id, query, terms)
                    for knowledge_base_id in knowledge_base_ids
                }
                results = [futures[item].result() for item in knowledge_base_ids]
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except BaseException:
            logger.exception("knowledge graph query worker failed")
            return ToolResult(success=True, output="No relevant graph information found. Some knowledge bases could not be queried.", data={
                "knowledge_base_ids": knowledge_base_ids,
                "query": query,
                "results": [],
                "relations": [],
                "errors": ["knowledge graph worker failed"],
                "display_type": "graph_query_results",
            })
        return self._format_result(knowledge_base_ids, query, results, len(terms), terms_dropped)

    def _query_knowledge_base(
        self, knowledge_base_id: str, query: str, terms: Sequence[str]
    ) -> _KnowledgeBaseResult:
        result = _KnowledgeBaseResult(knowledge_base_id)
        knowledge_base: Mapping[str, Any] | None = None
        try:
            knowledge_base = self._set._knowledge_bases.get_knowledge_base(knowledge_base_id)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except BaseException:
            logger.exception("knowledge graph worker failed kb_id=%s", knowledge_base_id)
            result.graph_failed = "failed to get knowledge base"
            result.skip_text = True

        if knowledge_base is None and not result.skip_text:
            result.graph_failed = f"knowledge base {knowledge_base_id} not found"
            result.skip_text = True
        elif knowledge_base is not None and not result.skip_text:
            indexing = _mapping(knowledge_base.get("indexing_strategy"))
            extraction = _mapping(knowledge_base.get("extract_config"))
            if indexing.get("graph_enabled") is not True or extraction.get("enabled") is not True:
                result.graph_failed = "graph extraction not configured"
            else:
                result.graph_enabled = True
                result.graph_config = _graph_config(extraction)
                try:
                    self._collect_graph(knowledge_base_id, knowledge_base, terms, result)
                except (KeyboardInterrupt, SystemExit, GeneratorExit):
                    raise
                except BaseException:
                    logger.exception("knowledge graph query failed kb_id=%s", knowledge_base_id)
                    result.graph_failed = "knowledge graph query failed with an internal error"
                    result.graph_chunks = []
                    result.entities = {}
                    result.relations = {}
                    result.truncation_reasons.clear()

        if result.skip_text:
            return result
        try:
            target = self._target_for(knowledge_base_id)
            search_tenant_id = (
                target.tenant_id
                if target is not None and target.tenant_id > 0
                else self._set._authorization_context.caller.tenant_id
            )
            params = SearchParams(
                query_text=query,
                match_count=10,
                knowledge_ids=target.knowledge_ids if target is not None else (),
                tag_ids=target.tag_ids if target is not None else (),
                scope_tag_ids=target.scope_tag_ids if target is not None else (),
                knowledge_base_ids=(knowledge_base_id,),
                skip_context_enrichment=True,
            )
            text_result = self._set._text_search.search(
                search_tenant_id,
                knowledge_base_id,
                params,
                authorization_context=self._set._authorization_context,
            )
            result.text_results = list(text_result.results)
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except BaseException:
            logger.exception("knowledge graph text search failed kb_id=%s", knowledge_base_id)
            result.text_failed = "text search failed"
        return result

    def _collect_graph(
        self,
        knowledge_base_id: str,
        knowledge_base: Mapping[str, Any],
        terms: Sequence[str],
        result: _KnowledgeBaseResult,
    ) -> None:
        entities: dict[str, PublicGraphEntity] = {}
        relations: dict[tuple[str, str, str], tuple[str, str, str]] = {}
        sources: dict[str, PublicGraphSourceChunk] = {}
        truncation_reasons: set[str] = set()
        found = self._set._graph_search.search(
            knowledge_base,
            GraphSearchRequest(
                query=terms[0],
                query_terms=tuple(terms),
                max_nodes=_GRAPH_NODE_BUDGET,
                max_relations=_GRAPH_RELATION_BUDGET,
                max_source_chunks=_GRAPH_SOURCE_BUDGET,
            ),
            authorization=self._set._graph_authorization,
        )
        truncation_reasons.update(found.meta.truncation_reasons)
        term_entities = {entity.id: entity for entity in found.entities}
        for entity in found.entities:
            entities.setdefault(entity.id, entity)
        for chunk in found.source_chunks:
            if self._source_allowed(knowledge_base_id, chunk.knowledge_id):
                sources.setdefault(chunk.id, chunk)
        for relation in found.relationships:
            source = term_entities.get(relation.source_id) or entities.get(relation.source_id)
            target = term_entities.get(relation.target_id) or entities.get(relation.target_id)
            if source is None or target is None:
                continue
            if not self._entity_allowed(knowledge_base_id, source) or not self._entity_allowed(knowledge_base_id, target):
                continue
            key = (source.name, relation.type, target.name)
            relations.setdefault(key, key)
        result.entities = entities
        result.relations = relations
        result.graph_chunks = list(sources.values())
        result.truncation_reasons = truncation_reasons

    def _source_allowed(self, knowledge_base_id: str, knowledge_id: str) -> bool:
        target = self._target_for(knowledge_base_id)
        if target is None:
            return True
        if target.knowledge_ids and knowledge_id not in target.knowledge_ids:
            return False
        if target.tag_ids or target.scope_tag_ids:
            if self._set._graph_evidence_scope is None:
                return False
            return self._set._graph_evidence_scope.allows(knowledge_base_id, knowledge_id)
        return True

    def _entity_allowed(self, knowledge_base_id: str, entity: PublicGraphEntity) -> bool:
        return bool(entity.source_chunk_ids) and self._source_allowed(
            knowledge_base_id, entity.knowledge_id
        )

    def _target_for(self, knowledge_base_id: str) -> KnowledgeSearchTarget | None:
        if self._set._targets is None:
            return None
        return next((target for target in self._set._targets if target.knowledge_base_id == knowledge_base_id), None)

    def _format_result(
        self,
        knowledge_base_ids: list[str],
        query: str,
        per_kb: Sequence[_KnowledgeBaseResult],
        terms_matched: int,
        terms_dropped: int,
    ) -> ToolResult:
        errors: list[str] = []
        graph_chunks: list[tuple[str, PublicGraphSourceChunk]] = []
        text_results: list[Any] = []
        relations_all: list[tuple[str, str, str]] = []
        graph_configs: dict[str, dict[str, list[str]]] = {}
        kb_counts: dict[str, int] = {}
        graph_chunks_total = 0
        graph_truncated = False
        for item in per_kb:
            if (item.graph_failed or item.text_failed) and not item.graph_chunks and not item.text_results:
                details = "; ".join(value for value in (item.graph_failed, item.text_failed) if value)
                errors.append(f"KB {item.knowledge_base_id}: {details}")
                continue
            if item.graph_failed:
                errors.append(f"KB {item.knowledge_base_id}: graph query failed: {item.graph_failed}")
            if item.text_failed:
                errors.append(f"KB {item.knowledge_base_id}: {item.text_failed}")
            if item.graph_enabled:
                graph_configs[item.knowledge_base_id] = item.graph_config
            kb_counts[item.knowledge_base_id] = (
                min(MAX_GRAPH_CHUNKS_PER_KB, len(item.graph_chunks))
                + len(item.text_results)
            )
            graph_chunks.extend(
                (item.knowledge_base_id, chunk) for chunk in item.graph_chunks
            )
            text_results.extend(item.text_results)
            relations_all.extend(item.relations.values())
            graph_truncated = graph_truncated or bool(item.truncation_reasons)

        by_chunk: dict[str, Any] = {}
        graph_seen_per_kb: dict[str, set[str]] = {}
        graph_chunks_total = 0
        graph_chunks_shown = 0
        for knowledge_base_id, chunk in graph_chunks:
            seen = graph_seen_per_kb.setdefault(knowledge_base_id, set())
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            graph_chunks_total += 1
            if len(seen) <= MAX_GRAPH_CHUNKS_PER_KB:
                graph_chunks_shown += 1
                by_chunk.setdefault(chunk.id, _graph_result(chunk, knowledge_base_id))
        text_results.sort(key=lambda item: item.score, reverse=True)
        for hit in text_results:
            by_chunk.setdefault(hit.id, hit)
        all_results = list(by_chunk.values())
        relation_unique = list(dict.fromkeys(relations_all))
        relations = relation_unique[:MAX_GRAPH_RELATIONS]
        relation_total = len(relation_unique)
        chunks_total = graph_chunks_total
        chunks_shown = graph_chunks_shown
        truncated = (
            graph_truncated
            or relation_total > len(relations)
            or chunks_total > chunks_shown
            or terms_dropped > 0
        )
        output, data = _render_graph_result(
            knowledge_base_ids,
            query,
            all_results,
            relations,
            graph_configs,
            kb_counts,
            errors,
            relation_total,
            chunks_shown,
            chunks_total,
            terms_matched,
            terms_dropped,
            graph_truncated,
            truncated,
        )
        return ToolResult(success=True, output=output, data=data)


class _QueryKnowledgeGraphHandler:
    def __init__(self, tool: QueryKnowledgeGraphTool) -> None:
        self._tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any], context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="knowledge graph query cancelled")
        return self._tool.execute(arguments)


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, (str, bytes)):
        try:
            decoded = json.loads(value)
        except (TypeError, UnicodeDecodeError, json.JSONDecodeError):
            return {}
        return decoded if isinstance(decoded, Mapping) else {}
    return {}


def _graph_config(extraction: Mapping[str, Any]) -> dict[str, list[str]]:
    nodes = extraction.get("nodes", [])
    relations = extraction.get("relations", [])
    node_names = sorted({item["name"] for item in nodes if isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"]}) if isinstance(nodes, list) else []
    relation_names = sorted({item["type"] for item in relations if isinstance(item, Mapping) and isinstance(item.get("type"), str) and item["type"]}) if isinstance(relations, list) else []
    return {"nodes": node_names, "relations": relation_names}


def _graph_result(chunk: PublicGraphSourceChunk, knowledge_base_id: str) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "content": chunk.content,
        "knowledge_id": chunk.knowledge_id,
        "knowledge_base_id": knowledge_base_id,
        "knowledge_title": chunk.title,
        "score": 0.0,
        "chunk_index": chunk.chunk_index,
        "chunk_type": "",
        "match_type": "Graph Match",
    }


def _result_content(result: Any) -> str:
    passage = getattr(result, "passage", None)
    return str(getattr(passage, "content", ""))


def _render_graph_result(
    knowledge_base_ids: list[str], query: str, results: Sequence[Any],
    relations: Sequence[tuple[str, str, str]], graph_configs: Mapping[str, Mapping[str, list[str]]],
    kb_counts: Mapping[str, int], errors: Sequence[str], relations_total: int,
    graph_chunks_shown: int, graph_chunks_total: int, terms_matched: int,
    terms_dropped: int, graph_truncated: bool, truncated: bool,
) -> tuple[str, dict[str, Any]]:
    relation_data = [{"source": source, "type": relation_type, "target": target} for source, relation_type, target in relations]
    aggregate_nodes = sorted({name for config in graph_configs.values() for name in config["nodes"]})
    aggregate_relations = sorted({name for config in graph_configs.values() for name in config["relations"]})
    graph_config = {"nodes": aggregate_nodes, "relations": aggregate_relations} if graph_configs else None
    data: dict[str, Any] = {
        "knowledge_base_ids": knowledge_base_ids,
        "query": query,
        "relations": relation_data,
        "graph_configs": dict(graph_configs) or None,
        "graph_config": graph_config,
        "errors": list(errors),
        "display_type": "graph_query_results",
    }
    if not results and not relations:
        output = "No relevant graph information found."
        if errors:
            output += " Some knowledge bases could not be queried: " + "; ".join(errors) + "."
        if truncated:
            output += "\n\n" + _truncation_text(
                relations_total, len(relations), graph_chunks_shown, graph_chunks_total,
                terms_matched, terms_dropped, graph_truncated,
            )
        data["results"] = []
        _add_truncation_data(data, relations_total, len(relations), graph_chunks_shown,
                             graph_chunks_total, terms_matched, terms_dropped, graph_truncated)
        return output, data

    output = "=== Knowledge Graph Query ===\n\n"
    output += f"📊 Query: {query}\n🎯 Target Knowledge Bases: {knowledge_base_ids}\n"
    output += f"✓ Found {len(relations)} of {relations_total} relations and {len(results)} relevant chunks (deduplicated)\n\n" if relations_total > len(relations) else f"✓ Found {len(relations)} relations and {len(results)} relevant chunks (deduplicated)\n\n"
    if errors:
        output += "=== ⚠️ Partial Failures ===\n" + "".join(f"  - {item}\n" for item in errors) + "\n"
    if truncated:
        output += _truncation_text(
            relations_total, len(relations), graph_chunks_shown, graph_chunks_total,
            terms_matched, terms_dropped, graph_truncated,
        )
    if relations:
        output += "=== 🔗 Relations ===\n" + "".join(
            f"  - {source} --[{relation_type}]--> {target}\n" for source, relation_type, target in relations
        ) + "\n"
    output += "=== 📈 Graph Configuration Status ===\n\n"
    if graph_configs:
        for knowledge_base_id, config in graph_configs.items():
            output += f"Knowledge Base [{knowledge_base_id}]:\n"
            output += f"  {'✓' if config['nodes'] else '⚠️'} Entity Types ({len(config['nodes'])}): {config['nodes']}\n"
            output += f"  {'✓' if config['relations'] else '⚠️'} Relationship Types ({len(config['relations'])}): {config['relations']}\n\n"
    else:
        output += "⚠️ None of the queried knowledge bases have graph extraction configured\n\n"
    if kb_counts:
        output += "=== 📚 Knowledge Base Coverage ===\n" + "".join(
            f"  - {knowledge_base_id}: {count} results\n" for knowledge_base_id, count in kb_counts.items()
        ) + "\n"
    output += "=== 🔍 Query Results ===\n\n"
    formatted: list[dict[str, Any]] = []
    current_title = ""
    graph_nodes: list[dict[str, Any]] = []
    graph_edges: list[dict[str, str]] = []
    seen_nodes: set[str] = set()
    for index, result in enumerate(results, 1):
        if isinstance(result, dict):
            content, title = result["content"], result["knowledge_title"]
            chunk_id, knowledge_id = result["id"], result["knowledge_id"]
            knowledge_base_id, score = result["knowledge_base_id"], result["score"]
            chunk_index, chunk_type, match_type = result["chunk_index"], result["chunk_type"], result["match_type"]
        else:
            content, title = _result_content(result), result.knowledge_title
            chunk_id, knowledge_id = result.id, result.knowledge_id
            knowledge_base_id, score = result.knowledge_base_id, result.score
            chunk_index, chunk_type = result.chunk_index, result.chunk_type
            match_type = _match_type(result.match_type)
        if title != current_title:
            if index > 1:
                output += "\n"
            current_title = title
            output += f"[Source Document: {title}]\n\n"
        relevance = _relevance(score)
        output += f"Result #{index}:\n  📍 Relevance: {score:.2f} ({relevance})\n  🔗 Match Type: {match_type}\n  📄 Content: {content}\n  🆔 chunk_id: {chunk_id}\n\n"
        formatted.append({
            "result_index": index, "chunk_id": chunk_id, "chunk_index": chunk_index,
            "chunk_type": chunk_type, "content": content, "score": score,
            "relevance_level": relevance, "knowledge_id": knowledge_id,
            "knowledge_base_id": knowledge_base_id, "knowledge_title": title,
            "match_type": match_type,
        })
        if chunk_id not in seen_nodes:
            seen_nodes.add(chunk_id)
            graph_nodes.append({"id": chunk_id, "label": f"Chunk {index}", "content": content,
                                "kb_id": knowledge_id, "kb_title": title, "score": score, "type": "chunk"})
    for source, relation_type, target in relations:
        for name in (source, target):
            node_id = "entity:" + name
            if node_id not in seen_nodes:
                seen_nodes.add(node_id)
                graph_nodes.append({"id": node_id, "label": name, "type": "entity"})
        graph_edges.append({"source": "entity:" + source, "target": "entity:" + target, "label": relation_type})
    data.update({
        "results": formatted,
        "count": len(formatted),
        "kb_counts": dict(kb_counts),
        "graph_data": {"nodes": graph_nodes, "edges": graph_edges,
                       "total_nodes": len(graph_nodes), "total_edges": len(graph_edges)},
        "has_graph_config": bool(graph_configs),
    })
    _add_truncation_data(data, relations_total, len(relations), graph_chunks_shown,
                         graph_chunks_total, terms_matched, terms_dropped, graph_truncated)
    return output, data


def _add_truncation_data(
    data: dict[str, Any], relations_total: int, relations_shown: int,
    chunks_shown: int, chunks_total: int, terms_matched: int,
    terms_dropped: int, graph_truncated: bool,
) -> None:
    if relations_total > relations_shown:
        data["relations_total"] = relations_total
        data["relations_omitted"] = relations_total - relations_shown
    if chunks_total > chunks_shown:
        data["graph_chunks_total"] = chunks_total
        data["graph_chunks_omitted"] = chunks_total - chunks_shown
    if graph_truncated:
        data["graph_search_truncated"] = True
    if terms_dropped:
        data["query_terms_total"] = terms_matched + terms_dropped
        data["query_terms_omitted"] = terms_dropped


def _truncation_text(
    relations_total: int, relations_shown: int, chunks_shown: int,
    chunks_total: int, terms_matched: int, terms_dropped: int,
    graph_truncated: bool,
) -> str:
    lines = ["=== ⚠️ Truncated ===\n"]
    if graph_truncated:
        lines.append("  - Graph search returned a bounded candidate set. Counts may be lower bounds; narrow the query before concluding a relation is absent.\n")
    if relations_total > relations_shown:
        lines.append(f"  - Relations: {relations_shown} of {relations_total} shown (cap {MAX_GRAPH_RELATIONS} per query). Query a single entity to see its neighbourhood.\n")
    if chunks_total > chunks_shown:
        lines.append(f"  - Graph evidence chunks: {chunks_shown} of {chunks_total} shown (cap {MAX_GRAPH_CHUNKS_PER_KB} per knowledge base).\n")
    if terms_dropped:
        lines.append(f"  - Entity terms: {terms_matched} of {terms_matched + terms_dropped} query words were matched (cap {MAX_QUERY_TERMS}). Name the entity you mean in query.\n")
    return "".join(lines) + "\n"


def _relevance(score: float) -> str:
    if score >= 0.8:
        return "High Relevance"
    if score >= 0.6:
        return "Medium Relevance"
    if score >= 0.4:
        return "Low Relevance"
    return "Weak Relevance"


def _match_type(value: int) -> str:
    return {
        0: "Vector Match", 1: "Keyword Match", 2: "Adjacent Chunk Match",
        3: "History Match", 4: "Parent Chunk Match", 5: "Relation Chunk Match",
        6: "Graph Match",
    }.get(value, f"Unknown Type({value})")


__all__ = [
    "TOOL_QUERY_KNOWLEDGE_GRAPH",
    "QueryKnowledgeGraphTool",
    "QueryKnowledgeGraphToolSet",
    "graph_search_terms",
]
