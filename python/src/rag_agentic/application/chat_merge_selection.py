"""Select the ranked retrieval input consumed by chat merge.

Ports ``PluginMerge.selectInputResults`` from Tencent/WeKnora's
``internal/application/service/chat_pipeline/merge.go`` (see LICENSE). When
reranking yields no results, it falls back to score-ranked search hits, keeps
graph evidence outside the ordinary top-k cut, and records genuine truncation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rag_agentic.application.knowledge_search_service import SearchHit

MATCH_TYPE_GRAPH = 6
RETRIEVAL_STAGE_MERGE = "merge"


@dataclass(frozen=True, slots=True)
class ChatMergeSelection:
    """Selected ranked hits and the candidate count for a merge-stage cut."""

    results: tuple[SearchHit, ...]
    used_rerank: bool
    truncation_candidates: int | None = None
    truncation_stage: str | None = None


def select_chat_merge_inputs(
    rerank_results: Sequence[SearchHit],
    search_results: Sequence[SearchHit],
    rerank_top_k: int,
) -> ChatMergeSelection:
    """Prefer reranked hits; otherwise score-sort and apply merge fallback top-k.

    Graph hits beyond ``rerank_top_k`` survive because entity retrieval bounds
    their count independently and a zero graph score should not hide them.
    ``truncation_candidates`` is set only if this stage actually drops hits.
    """
    if rerank_results:
        return ChatMergeSelection(tuple(rerank_results), used_rerank=True)

    ranked = sorted(search_results, key=lambda result: result.score, reverse=True)
    if rerank_top_k > 0 and len(ranked) > rerank_top_k:
        kept = ranked[:rerank_top_k]
        kept.extend(
            result
            for result in ranked[rerank_top_k:]
            if result.match_type == MATCH_TYPE_GRAPH
        )
        truncation_candidates = len(ranked) if len(kept) < len(ranked) else None
        ranked = kept
    else:
        truncation_candidates = None

    return ChatMergeSelection(
        tuple(ranked),
        used_rerank=False,
        truncation_candidates=truncation_candidates,
        truncation_stage=(
            RETRIEVAL_STAGE_MERGE if truncation_candidates is not None else None
        ),
    )


__all__ = [
    "MATCH_TYPE_GRAPH",
    "RETRIEVAL_STAGE_MERGE",
    "ChatMergeSelection",
    "select_chat_merge_inputs",
]
