"""Agent-facing semantic, keyword, and hybrid knowledge search.

This ports the Go ``SearchKnowledgeTool`` orchestration boundary. Retrieval,
reranking, evidence hydration, and tenant authorization remain in the existing
application services; this module validates the tool call, narrows authorized
targets, applies per-KB index fallback, and formats the agent-visible result.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import html
import logging
from typing import Any, Protocol

from rag_agentic.application.knowledge_search import (
    KnowledgeSearchTarget,
    RerankOptions,
    RetrievalConfig,
    SearchParams,
)
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.chat_merge_deduplication import (
    build_content_signature,
    inherit_image_evidence,
    is_image_evidence,
)
from rag_agentic.application.reranking import DEFAULT_MMR_LAMBDA, RerankDocument, select_mmr
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService, SearchHit
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool
from rag_agentic.searchutil import extract_snippet


logger = logging.getLogger(__name__)

TOOL_SEARCH_KNOWLEDGE = "search_knowledge"
SEARCH_MODE_HYBRID = "hybrid"
SEARCH_MODE_SEMANTIC = "semantic"
SEARCH_MODE_KEYWORD = "keyword"
DEFAULT_SEARCH_LIMIT = 10
MAX_SEARCH_LIMIT = 30

_DESCRIPTION = (
    "Search the knowledge bases in scope and return relevant chunks with their content. "
    'mode "hybrid" (default) combines semantic and keyword retrieval. "semantic" ranks by meaning '
    'and tolerates paraphrase. "keyword" matches literal terms and is useful for identifiers, error '
    "codes, product names, and exact phrases. A knowledge base without the requested index uses an "
    "available index and reports the fallback. Write a complete natural-language question in hybrid "
    "or semantic mode. Use exact terms in keyword mode. Returned chunks have chunk://N handles; use "
    "read_document to get more context."
)
_TOOL_PARAMETERS = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "A complete question, or exact terms in keyword mode", "minLength": 1},
        "mode": {"type": "string", "enum": ["hybrid", "semantic", "keyword"]},
        "knowledge_base_ids": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 10,
            "description": "Optional kb://N handles from the current authorized scope",
        },
        "limit": {"type": "integer", "minimum": 1, "maximum": 30},
    },
    "required": ["query"],
    "additionalProperties": False,
}


class KnowledgeBaseLookup(Protocol):
    def get_knowledge_base(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...


@dataclass(frozen=True, slots=True)
class _Mode:
    value: str
    fallback_reason: str = ""


@dataclass(frozen=True, slots=True)
class _TargetResult:
    knowledge_base_id: str
    mode: str
    hits: tuple[SearchHit, ...] = ()
    error: str = ""
    skipped: bool = False
    fallback_reason: str = ""
    knowledge_base_type: str = ""


class SearchKnowledgeToolSet:
    """Bind search tool definitions and handler to one authorized turn scope."""

    def __init__(
        self,
        knowledge_bases: KnowledgeBaseLookup,
        knowledge_search: KnowledgeSearchService,
        authorization_context: KnowledgeSearchAuthorizationContext,
        *,
        search_targets: Sequence[KnowledgeSearchTarget] | None = None,
    ) -> None:
        self._knowledge_bases = knowledge_bases
        self._knowledge_search = knowledge_search
        self._authorization_context = authorization_context
        self._targets = None if search_targets is None else tuple(search_targets)
        self._tool = SearchKnowledgeTool(self)
        self.definitions = (
            [Tool(type="function", function=FunctionDef(TOOL_SEARCH_KNOWLEDGE, _DESCRIPTION, _TOOL_PARAMETERS))]
            if search_targets is None or search_targets
            else []
        )
        self.handlers = (
            {TOOL_SEARCH_KNOWLEDGE: _SearchKnowledgeHandler(self._tool)}
            if self.definitions
            else {}
        )


class SearchKnowledgeTool:
    def __init__(self, tool_set: SearchKnowledgeToolSet) -> None:
        self._set = tool_set

    def execute(
        self,
        arguments: Mapping[str, Any],
        *,
        cancellation_event: Any = None,
        output_budget: int = 12_000,
    ) -> ToolResult:
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return ToolResult(success=False, error="query is required")
        query = query.strip()
        raw_mode = arguments.get("mode", "")
        if not isinstance(raw_mode, str):
            return ToolResult(success=False, error="mode must be one of hybrid, semantic, keyword")
        mode = raw_mode.strip().lower() or SEARCH_MODE_HYBRID
        if mode not in {SEARCH_MODE_HYBRID, SEARCH_MODE_SEMANTIC, SEARCH_MODE_KEYWORD}:
            return ToolResult(success=False, error=f"mode must be one of hybrid, semantic, keyword (got {raw_mode!r})")
        limit = _limit(arguments.get("limit", 0))
        if limit is None:
            return ToolResult(success=False, error="limit must be an integer from 1 to 30")

        targets = self._set._targets
        requested_ids = arguments.get("knowledge_base_ids", [])
        if not isinstance(requested_ids, list) or any(not isinstance(item, str) for item in requested_ids):
            return ToolResult(success=False, error="knowledge_base_ids must be an array of KB handles")
        if len(requested_ids) > 10:
            return ToolResult(success=False, error="knowledge_base_ids must contain at most 10 KB IDs")
        if requested_ids:
            if targets is None:
                return ToolResult(success=False, error="no knowledge base is in scope for this search")
            available = {target.knowledge_base_id for target in targets}
            outside = next((item for item in requested_ids if item not in available), None)
            if outside is not None:
                return ToolResult(success=False, error=f"knowledge base {outside} is outside the authorized search scope")
            wanted = set(requested_ids)
            targets = tuple(target for target in targets if target.knowledge_base_id in wanted)
        if not targets:
            return ToolResult(success=False, error="no knowledge base is in scope for this search")

        unique_targets: list[KnowledgeSearchTarget] = []
        seen: set[str] = set()
        for target in targets:
            if target.knowledge_base_id not in seen:
                unique_targets.append(target)
                seen.add(target.knowledge_base_id)
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(unique_targets))) as executor:
                futures = [
                    executor.submit(self._search_target, target, query, mode, limit, cancellation_event)
                    for target in unique_targets
                ]
                per_target = [future.result() for future in futures]
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception:
            logger.exception("knowledge search worker failed")
            return ToolResult(success=False, error="knowledge search failed with an internal error")

        failed = [item for item in per_target if item.error]
        searched = [item for item in per_target if not item.skipped]
        if not searched:
            return ToolResult(
                success=False,
                error="none of the selected knowledge bases has a chunk index; use a wiki or graph tool for this scope",
            )
        if failed and len(failed) == len(searched):
            message = "Knowledge search failed: " + "; ".join(
                f"{item.knowledge_base_id}: {item.error}" for item in failed
            ) + ". The knowledge bases were not searched, so this is not evidence that they lack the answer."
            return ToolResult(success=False, output=message, error=message)

        hits: list[tuple[str, str, SearchHit]] = []
        knowledge_base_types = {
            item.knowledge_base_id: item.knowledge_base_type
            for item in per_target
            if item.knowledge_base_type
        }
        fallbacks: list[dict[str, str]] = []
        for item in per_target:
            if item.error:
                continue
            for hit in item.hits:
                hits.append((item.knowledge_base_id, item.mode, hit))
            if item.mode != mode:
                fallbacks.append({
                    "knowledge_base_id": item.knowledge_base_id,
                    "mode": item.mode,
                    "reason": item.fallback_reason or "requested index unavailable",
                })
        hits = _deduplicate_hits(hits)
        if hits:
            mmr_documents = [
                RerankDocument(
                    id=hit.id,
                    passage=hit.passage,
                    score=hit.score,
                    match_type=hit.match_type,
                    vector_score=hit.vector_score,
                    knowledge_id=hit.knowledge_id,
                    knowledge_source=hit.knowledge_source,
                    metadata=dict(hit.metadata) if hit.metadata is not None else None,
                )
                for _, _, hit in hits
            ]
            picks = select_mmr(mmr_documents, min(limit, len(hits)), DEFAULT_MMR_LAMBDA)
            hits = [hits[index] for index in picks]
            hits.sort(key=lambda row: (-row[2].score, row[0], row[2].id))
        return _format_within_budget(
            query,
            mode,
            unique_targets,
            hits,
            failed,
            fallbacks,
            max(0, output_budget) * 4 // 5,
            knowledge_base_types,
        )

    def _lookup_kb(self, knowledge_base_id: str) -> Mapping[str, Any] | None:
        try:
            return self._set._knowledge_bases.get_knowledge_base(knowledge_base_id)
        except Exception:
            logger.warning("failed to resolve knowledge base mode kb_id=%s", knowledge_base_id, exc_info=True)
            return None

    def _search_target(
        self,
        target: KnowledgeSearchTarget,
        query: str,
        requested_mode: str,
        limit: int,
        cancellation_event: Any,
    ) -> _TargetResult:
        kb = self._lookup_kb(target.knowledge_base_id)
        mode = _resolve_mode(requested_mode, kb)
        if mode.fallback_reason == "no chunk index":
            return _TargetResult(target.knowledge_base_id, mode.value, skipped=True)
        strategy = kb.get("retrieval_config") if isinstance(kb, Mapping) else None
        retrieval_config = _retrieval_config(strategy)
        candidate_limit = max(limit, retrieval_config.embedding_top_k or MAX_SEARCH_LIMIT)
        vector_threshold, keyword_threshold = target.recall_thresholds(0.6, 0.5)
        params = SearchParams(
            query_text=query,
            vector_threshold=vector_threshold,
            keyword_threshold=keyword_threshold,
            match_count=min(candidate_limit, 500),
            disable_keywords_match=mode.value == SEARCH_MODE_SEMANTIC,
            disable_vector_match=mode.value == SEARCH_MODE_KEYWORD,
            knowledge_ids=target.knowledge_ids,
            tag_ids=target.tag_ids,
            scope_tag_ids=target.scope_tag_ids,
            knowledge_base_ids=(target.knowledge_base_id,),
            rerank=RerankOptions(enabled=True, top_k=min(candidate_limit, 500)),
        )
        try:
            result = self._set._knowledge_search.search(
                target.tenant_id,
                target.knowledge_base_id,
                params,
                retrieval_config=retrieval_config,
                model_tenant_id=self._set._authorization_context.caller.tenant_id,
                cancellation_event=cancellation_event,
                authorization_context=self._set._authorization_context,
            )
        except (KeyboardInterrupt, SystemExit, GeneratorExit):
            raise
        except Exception as exc:
            logger.warning("knowledge search failed kb_id=%s", target.knowledge_base_id, exc_info=True)
            return _TargetResult(
                target.knowledge_base_id,
                mode.value,
                error=str(exc) or "search failed",
                fallback_reason=mode.fallback_reason,
                knowledge_base_type=_string(kb.get("type")) if isinstance(kb, Mapping) else "",
            )
        return _TargetResult(
            target.knowledge_base_id,
            mode.value,
            tuple(result.results),
            fallback_reason=mode.fallback_reason,
            knowledge_base_type=_string(kb.get("type")) if isinstance(kb, Mapping) else "",
        )


class _SearchKnowledgeHandler:
    def __init__(self, tool: SearchKnowledgeTool) -> None:
        self._tool = tool

    def execute_with_context(self, arguments: Mapping[str, Any], context: ToolCallContext) -> ToolResult:
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="knowledge search cancelled")
        return self._tool.execute(
            arguments,
            cancellation_event=context.cancellation_event,
            output_budget=getattr(context, "output_budget", 12_000),
        )


def _limit(value: Any) -> int | None:
    if value is None or (type(value) is int and value == 0):
        return DEFAULT_SEARCH_LIMIT
    if type(value) is not int or value < 1 or value > MAX_SEARCH_LIMIT:
        return None
    return value


def _resolve_mode(requested: str, kb: Mapping[str, Any] | None) -> _Mode:
    if not isinstance(kb, Mapping):
        return _Mode(requested)
    strategy = kb.get("indexing_strategy")
    if not isinstance(strategy, Mapping):
        vector_enabled = keyword_enabled = True
    else:
        vector_enabled = strategy.get("vector_enabled") is True
        keyword_enabled = strategy.get("keyword_enabled") is True
        if not any(strategy.get(key) is True for key in ("vector_enabled", "keyword_enabled", "wiki_enabled", "graph_enabled")):
            vector_enabled = keyword_enabled = True
    faq = kb.get("type") == "faq"
    keyword_enabled = keyword_enabled and not faq
    if not vector_enabled and not keyword_enabled:
        return _Mode(requested, "no chunk index")
    if requested == SEARCH_MODE_KEYWORD and not keyword_enabled:
        return _Mode(SEARCH_MODE_SEMANTIC, "FAQ bases are indexed for semantic search only" if faq else "no keyword index")
    if requested == SEARCH_MODE_SEMANTIC and not vector_enabled:
        return _Mode(SEARCH_MODE_KEYWORD, "no vector index")
    return _Mode(requested)


def _retrieval_config(value: Any) -> RetrievalConfig:
    if not isinstance(value, Mapping):
        return RetrievalConfig()
    return RetrievalConfig(
        embedding_top_k=_integer(value.get("embedding_top_k")),
        vector_threshold=_number(value.get("vector_threshold")),
        keyword_threshold=_number(value.get("keyword_threshold")),
        rerank_top_k=_integer(value.get("rerank_top_k")),
        rerank_threshold=_number(value.get("rerank_threshold")),
        rerank_model_id=value.get("rerank_model_id") if isinstance(value.get("rerank_model_id"), str) else "",
    )


def _format_result(
    query: str,
    requested_mode: str,
    targets: Sequence[KnowledgeSearchTarget],
    hits: Sequence[tuple[str, str, SearchHit]],
    failed: Sequence[_TargetResult],
    fallbacks: Sequence[Mapping[str, str]],
    knowledge_base_types: Mapping[str, str],
) -> ToolResult:
    data: dict[str, Any] = {
        "knowledge_base_ids": [target.knowledge_base_id for target in targets],
        "query": query,
        "queries": [query],
        "mode": requested_mode,
        "requested_mode": requested_mode,
        "results": [],
        "count": 0,
        "display_type": "search_results",
    }
    if fallbacks:
        data["mode_fallbacks"] = list(fallbacks)
        effective_modes = {item["mode"] for item in fallbacks}
        if len(effective_modes) == 1 and len(fallbacks) == len(targets):
            data["mode"] = next(iter(effective_modes))
    if failed:
        data["partial_failures"] = [f"{item.knowledge_base_id}: {item.error}" for item in failed]
    if not hits:
        message = f"No matching chunks for {query!r} (mode={data['mode']}) in {len(targets)} knowledge base(s)."
        if failed:
            message += " Some knowledge bases could not be searched, so this is not evidence that they lack the answer: " + "; ".join(data["partial_failures"]) + "."
        return ToolResult(success=True, output=message, data=data)

    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    output = [f'<search_results count="{len(hits)}" mode="{html.escape(str(data["mode"]), quote=True)}">', f"<query>{html.escape(query)}</query>"]
    for index, (kb_id, used_mode, hit) in enumerate(hits, start=1):
        counts[kb_id] = counts.get(kb_id, 0) + 1
        content = hit.passage.content
        snippet = extract_snippet(content, query) or content[:600].strip()
        output.append(
            f'<chunk rank="{index}" chunk_id="{html.escape(hit.id, quote=True)}" '
            f'chunk_index="{hit.chunk_index}" knowledge_id="{html.escape(hit.knowledge_id, quote=True)}" '
            f'knowledge_base_id="{html.escape(kb_id, quote=True)}" score="{hit.score:.3f}">'
        )
        if snippet:
            output.append(f"<match_snippet>{html.escape(snippet)}</match_snippet>")
        output.append(f"<content>{html.escape(content)}</content></chunk>")
        row: dict[str, Any] = {
            "result_index": index,
            "chunk_id": hit.id,
            "chunk_index": hit.chunk_index,
            "content": content,
            "chunk_type": hit.chunk_type,
            "knowledge_id": hit.knowledge_id,
            "knowledge_base_id": kb_id,
            "knowledge_title": hit.knowledge_title,
            "knowledge_metadata": hit.knowledge_custom_metadata,
            "knowledge_base_type": knowledge_base_types.get(kb_id, ""),
            "match_type": hit.match_type,
            "match_snippet": snippet,
            "score": hit.score,
            "source_query": query,
            "query_type": used_mode,
        }
        if hit.knowledge_filename:
            row["knowledge_filename"] = hit.knowledge_filename
        if hit.source_locators:
            row["source_locators"] = list(hit.source_locators)
        if hit.matched_images:
            row["images"] = [dict(image) for image in hit.matched_images]
        rows.append(row)
    output.append("</search_results>")
    data["results"] = rows
    data["count"] = len(rows)
    data["kb_counts"] = counts
    return ToolResult(success=True, output="\n".join(output), data=data)


def _format_within_budget(
    query: str,
    mode: str,
    targets: Sequence[KnowledgeSearchTarget],
    hits: Sequence[tuple[str, str, SearchHit]],
    failed: Sequence[_TargetResult],
    fallbacks: Sequence[Mapping[str, str]],
    budget: int,
    knowledge_base_types: Mapping[str, str],
) -> ToolResult:
    result = _format_result(query, mode, targets, hits, failed, fallbacks, knowledge_base_types)
    if len(hits) <= 1 or len(result.output) <= budget:
        return result
    best = 1
    result = _format_result(query, mode, targets, hits[:best], failed, fallbacks, knowledge_base_types)
    low, high = 2, len(hits) - 1
    while low <= high:
        middle = low + (high - low) // 2
        candidate = _format_result(query, mode, targets, hits[:middle], failed, fallbacks, knowledge_base_types)
        if len(candidate.output) <= budget:
            best, result = middle, candidate
            low = middle + 1
        else:
            high = middle - 1
    result.data["omitted_for_budget"] = len(hits) - best
    return result


def _deduplicate_hits(
    hits: Sequence[tuple[str, str, SearchHit]],
) -> list[tuple[str, str, SearchHit]]:
    ordered = sorted(hits, key=lambda row: -row[2].score)
    seen: set[str] = set()
    content_rows: dict[str, int] = {}
    output: list[tuple[str, str, SearchHit]] = []
    for row in ordered:
        hit = row[2]
        keys = ["id:" + hit.id]
        is_text = hit.chunk_type in ("", "text")
        if hit.knowledge_id and is_text:
            keys.append(f"position:{hit.knowledge_id}#{hit.chunk_index}")
        if any(key in seen for key in keys):
            continue
        signature = "" if is_image_evidence(hit) else build_content_signature(hit.passage.content)
        if signature and signature in content_rows:
            prior_index = content_rows[signature]
            prior = output[prior_index]
            output[prior_index] = (prior[0], prior[1], inherit_image_evidence(prior[2], hit))
            continue
        output.append(row)
        for key in keys:
            seen.add(key)
        if signature:
            content_rows[signature] = len(output) - 1
    return output


def _integer(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _number(value: Any) -> float:
    return float(value) if type(value) in (int, float) else 0.0


def _string(value: Any) -> str:
    return value if isinstance(value, str) else ""


__all__ = ["TOOL_SEARCH_KNOWLEDGE", "SearchKnowledgeTool", "SearchKnowledgeToolSet"]
