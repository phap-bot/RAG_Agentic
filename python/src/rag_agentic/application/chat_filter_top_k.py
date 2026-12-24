"""Deterministically cap chat retrieval results after merge/reranking.

Ports ``PluginFilterTopK`` and parent-slot aggregation from
``internal/application/service/chat_pipeline/filter_top_k.go``. Image evidence
inheritance uses the shared Go-compatible helper in ``chat_merge_deduplication``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_merge_deduplication import inherit_image_evidence
from rag_agentic.application.chat_pipeline import FILTER_TOP_K, EventType, NextPlugin, PluginError
from rag_agentic.application.knowledge_search_service import SearchHit

MATCH_TYPE_PARENT_CHUNK = 4
RETRIEVAL_STAGE_FILTER_TOP_K = "filter_top_k"
IMAGE_KEEP_METADATA_KEY = "kept_by"


class FilterTopKPlugin:
    """Filter the most relevant chat hits while preserving kept evidence."""

    def __init__(self, event_manager: Any | None = None) -> None:
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [FILTER_TOP_K]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.needs_retrieval():
            return next_plugin()

        if chat_manage.merge_result:
            attribute = "merge_result"
        elif chat_manage.rerank_result:
            attribute = "rerank_result"
        elif chat_manage.search_result:
            attribute = "search_result"
        else:
            return next_plugin()

        results = getattr(chat_manage, attribute)
        if chat_manage.parent_slot_aggregation:
            results = collapse_parent_slots(results)

        results = sort_search_results_deterministically(results)
        top_k = chat_manage.rerank_top_k
        if top_k > 0 and len(results) > top_k:
            filtered = top_k_keeping_kept(results, top_k)
            if len(filtered) < len(results):
                chat_manage.record_retrieval_cut(
                    RETRIEVAL_STAGE_FILTER_TOP_K, len(results)
                )
            results = filtered
        setattr(chat_manage, attribute, results)
        return next_plugin()


def sort_search_results_deterministically(
    results: Sequence[SearchHit | None],
) -> list[SearchHit | None]:
    """Sort by relevance and stable metadata tie-breakers, with nils last."""
    return sorted(
        results,
        key=lambda hit: (
            hit is None,
            -(hit.score) if hit is not None else 0.0,
            hit.knowledge_id if hit is not None else "",
            hit.chunk_type if hit is not None else "",
            hit.chunk_index if hit is not None else 0,
            hit.id if hit is not None else "",
        ),
    )


def top_k_keeping_kept(
    results: Sequence[SearchHit | None], top_k: int
) -> list[SearchHit | None]:
    """Keep top ordinary hits followed by every explicitly protected hit."""
    ranked: list[SearchHit | None] = []
    kept: list[SearchHit | None] = []
    for result in results:
        metadata = result.metadata if result is not None else None
        if metadata and metadata.get(IMAGE_KEEP_METADATA_KEY):
            kept.append(result)
        else:
            ranked.append(result)
    return ranked[:top_k] + kept


def collapse_parent_slots(
    results: Sequence[SearchHit | None],
) -> list[SearchHit]:
    """Give each resolved parent one slot and retain its strongest child IDs."""
    groups: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for result in results:
        if result is None:
            continue
        key = result.parent_chunk_id or result.id
        group = groups.get(key)
        if group is None:
            group = {"parent": None, "best": None, "score": 0.0,
                     "child_ids": [], "image_sources": []}
            groups[key] = group
            order.append(key)
        if result.score > group["score"]:
            group["score"] = result.score
        if _is_image_evidence(result):
            group["image_sources"].append(result)
        if result.match_type == MATCH_TYPE_PARENT_CHUNK:
            if group["parent"] is None:
                group["parent"] = result
            group["child_ids"].extend(
                child_id for child_id in result.sub_chunk_ids
                if child_id and child_id != result.id
            )
            continue
        group["child_ids"].append(result.id)
        best = group["best"]
        if best is None or result.score > best.score:
            group["best"] = result

    collapsed: list[SearchHit] = []
    for key in order:
        group = groups[key]
        chosen: SearchHit | None = group["parent"] or group["best"]
        if chosen is None:
            continue
        chosen_original = chosen
        chosen = replace(chosen, score=group["score"])
        for source in group["image_sources"]:
            if source is not chosen_original:
                chosen = inherit_image_evidence(chosen, source)
        sub_chunk_ids: list[str] = []
        for chunk_id in group["child_ids"]:
            if chunk_id != chosen.id and chunk_id not in sub_chunk_ids:
                sub_chunk_ids.append(chunk_id)
        if sub_chunk_ids:
            chosen = replace(chosen, sub_chunk_ids=tuple(sub_chunk_ids))
        collapsed.append(chosen)
    return collapsed


def _is_image_evidence(result: SearchHit) -> bool:
    metadata = result.metadata or {}
    return (
        bool(result.matched_images)
        or result.chunk_type == "image_vector"
        or metadata.get("image_vector_match") == "true"
        or metadata.get(IMAGE_KEEP_METADATA_KEY) == "image_vector"
    )


__all__ = [
    "FILTER_TOP_K",
    "MATCH_TYPE_PARENT_CHUNK",
    "RETRIEVAL_STAGE_FILTER_TOP_K",
    "FilterTopKPlugin",
    "collapse_parent_slots",
    "sort_search_results_deterministically",
    "top_k_keeping_kept",
]
