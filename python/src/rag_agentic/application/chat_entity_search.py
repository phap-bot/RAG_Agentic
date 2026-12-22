"""Retrieve live chunk evidence for entities extracted from a chat query."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import logging
from typing import Any, Callable, Sequence

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_merge_deduplication import deduplicate_chat_results
from rag_agentic.application.chat_pipeline import ENTITY_SEARCH, EventType, NextPlugin, PluginError
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_search_service import SearchHit

logger = logging.getLogger(__name__)
MATCH_TYPE_GRAPH = 6
MAX_ENTITY_CHUNKS = 30
MAX_GRAPH_TARGETS_IN_FLIGHT = 4

EntityEvidenceResolver = Callable[
    [KnowledgeSearchTarget, Sequence[str], Any], Sequence[SearchHit]
]


class ChatEntitySearchPlugin:
    """Search only graph-enabled target namespaces and append live evidence.

    The resolver owns graph repository access and current chunk/knowledge
    validation. This stage owns request-scope filtering, bounded fan-out,
    seen-hit removal, graph scoring semantics and deduplication.
    """

    def __init__(
        self,
        event_manager: Any | None,
        evidence_for: EntityEvidenceResolver,
    ) -> None:
        self._evidence_for = evidence_for
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [ENTITY_SEARCH]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.entity:
            return next_plugin()
        enabled = set(chat_manage.entity_kb_ids)
        targets = [
            target
            for target in chat_manage.search_targets
            if target is not None
            and target.knowledge_base_id
            and target.knowledge_base_id in enabled
            and (
                target.target_type == "knowledge_base"
                or (target.target_type == "knowledge" and bool(target.knowledge_ids))
            )
        ]
        whole_kbs = {
            target.knowledge_base_id
            for target in targets
            if target.target_type == "knowledge_base"
        }
        targets = [
            target for target in targets
            if target.target_type == "knowledge_base"
            or target.knowledge_base_id not in whole_kbs
        ]
        if not targets:
            return next_plugin()

        existing_ids = {result.id for result in chat_manage.search_result}

        def search(target):
            return self._evidence_for(
                target, tuple(chat_manage.entity), chat_manage.cancellation_event
            )

        hits: list[SearchHit] = []
        with ThreadPoolExecutor(
            max_workers=min(MAX_GRAPH_TARGETS_IN_FLIGHT, len(targets)),
            thread_name_prefix="chat-entity-search",
        ) as pool:
            futures = {pool.submit(search, target): target for target in targets}
            for future in as_completed(futures):
                try:
                    hits.extend(future.result())
                except Exception:
                    target = futures[future]
                    logger.warning(
                        "entity evidence lookup failed kb_id=%s", target.knowledge_base_id,
                        exc_info=True,
                    )

        graph_hits: list[SearchHit] = []
        seen = set(existing_ids)
        for hit in hits:
            if hit.id in seen:
                continue
            seen.add(hit.id)
            graph_hits.append(replace(hit, score=0.0, match_type=MATCH_TYPE_GRAPH))
            if len(graph_hits) >= MAX_ENTITY_CHUNKS:
                break
        chat_manage.search_result = list(
            deduplicate_chat_results([*chat_manage.search_result, *graph_hits])
        )
        return next_plugin()


__all__ = [
    "MATCH_TYPE_GRAPH",
    "MAX_ENTITY_CHUNKS",
    "MAX_GRAPH_TARGETS_IN_FLIGHT",
    "ChatEntitySearchPlugin",
    "EntityEvidenceResolver",
]
