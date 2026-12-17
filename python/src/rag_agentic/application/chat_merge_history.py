"""Filter prior retrieval references before chat merge injects them.

Ports ``getSearchResultFromHistory`` / ``filterHistoryResults`` from Tencent/
WeKnora's ``internal/application/service/chat_pipeline`` and token overlap
from ``internal/searchutil/textutil.go`` (see LICENSE).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from rag_agentic.application.chat_merge_deduplication import deduplicate_chat_results
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.search_text import token_overlap_ratio, tokenize_simple

MATCH_TYPE_HISTORY = 3
MIN_HISTORY_SIMILARITY = 0.3
HISTORY_SCORE_DISCOUNT = 0.6
MAX_HISTORY_RESULTS = 3


@dataclass(frozen=True, slots=True)
class ChatMergeHistoryTurn:
    """One previous turn and the retrieval references used to answer it."""

    knowledge_references: Sequence[SearchHit] = ()


def latest_history_references(
    history: Sequence[ChatMergeHistoryTurn] | None,
) -> tuple[SearchHit, ...]:
    """Return references from the newest turn that has any, marked as history."""
    for turn in reversed(history or ()):
        if turn.knowledge_references:
            return tuple(
                replace(reference, match_type=MATCH_TYPE_HISTORY)
                for reference in turn.knowledge_references
            )
    return ()


def filter_history_references(
    history: Sequence[ChatMergeHistoryTurn] | None,
    current_results: Sequence[SearchHit],
    *,
    rewrite_query: str = "",
    query: str = "",
) -> tuple[SearchHit, ...]:
    """Keep recent references covering enough query terms and discount their rank.

    Similarity is the overlap coefficient (shared terms divided by the smaller
    token set), not Jaccard. This lets a short query match a relevant passage
    even when that passage contains substantial additional context.
    """
    raw = latest_history_references(history)
    if not raw:
        return ()

    existing_ids = {result.id for result in current_results}
    query_tokens = tokenize_simple(rewrite_query if rewrite_query else query)
    filtered: list[SearchHit] = []
    for result in raw:
        if result.id in existing_ids:
            continue
        content_tokens = tokenize_simple(result.passage.content)
        similarity = token_overlap_ratio(query_tokens, content_tokens)
        if similarity < MIN_HISTORY_SIMILARITY:
            continue

        metadata = dict(result.metadata or {})
        metadata["history_similarity"] = _format_similarity(similarity)
        filtered.append(
            replace(
                result,
                match_type=MATCH_TYPE_HISTORY,
                score=result.score * HISTORY_SCORE_DISCOUNT,
                metadata=metadata,
            )
        )
        if len(filtered) >= MAX_HISTORY_RESULTS:
            break
    return tuple(filtered)


def inject_history_references(
    history: Sequence[ChatMergeHistoryTurn] | None,
    current_results: Sequence[SearchHit],
    *,
    rewrite_query: str = "",
    query: str = "",
) -> tuple[SearchHit, ...]:
    """Append eligible history hits and run the same stable ID/content dedup.

    If no history hit qualifies, return the current sequence unchanged, matching
    ``PluginMerge.injectHistoryResults`` which only deduplicates after injection.
    """
    history_results = filter_history_references(
        history,
        current_results,
        rewrite_query=rewrite_query,
        query=query,
    )
    if not history_results:
        return tuple(current_results)
    return deduplicate_chat_results((*current_results, *history_results))


def _format_similarity(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


__all__ = [
    "HISTORY_SCORE_DISCOUNT",
    "MATCH_TYPE_HISTORY",
    "MAX_HISTORY_RESULTS",
    "MIN_HISTORY_SIMILARITY",
    "ChatMergeHistoryTurn",
    "filter_history_references",
    "inject_history_references",
    "latest_history_references",
]
