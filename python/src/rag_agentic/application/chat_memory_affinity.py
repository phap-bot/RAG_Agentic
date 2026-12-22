"""Apply a bounded per-user familiarity nudge after chat reranking."""

from __future__ import annotations

from dataclasses import replace
import logging
import math
from typing import Any, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import CHUNK_RERANK, EventType, NextPlugin, PluginError

logger = logging.getLogger(__name__)
AFFINITY_MAX_BOOST = 1.15
AFFINITY_FULL_HITS = 8.0
AFFINITY_MIN_HITS = 2
AFFINITY_MAX_LOOKUP = 200


class DocumentAffinityService(Protocol):
    def document_affinity(self, knowledge_ids: list[str]) -> dict[str, int]: ...


class ChatMemoryAffinityPlugin:
    """Nudge reranked hits from repeatedly used documents, then stable-sort."""

    def __init__(self, event_manager: Any | None, memory_service: DocumentAffinityService | None) -> None:
        self._memory_service = memory_service
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHUNK_RERANK]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        error = next_plugin()
        if error is not None or self._memory_service is None or not chat_manage.rerank_result:
            return error
        knowledge_ids: list[str] = []
        seen: set[str] = set()
        for result in chat_manage.rerank_result:
            if result.knowledge_id and result.knowledge_id not in seen:
                seen.add(result.knowledge_id)
                knowledge_ids.append(result.knowledge_id)
                if len(knowledge_ids) >= AFFINITY_MAX_LOOKUP:
                    break
        if not knowledge_ids:
            return None
        try:
            affinity = self._memory_service.document_affinity(knowledge_ids)
        except Exception:
            logger.warning("chat document affinity lookup failed", exc_info=True)
            return None
        boosted = 0
        for index, result in enumerate(chat_manage.rerank_result):
            hits = affinity.get(result.knowledge_id, 0)
            if hits < AFFINITY_MIN_HITS:
                continue
            chat_manage.rerank_result[index] = replace(
                result, score=result.score * affinity_factor(hits)
            )
            boosted += 1
        if boosted:
            chat_manage.rerank_result.sort(key=lambda result: result.score, reverse=True)
        return None


def affinity_factor(hits: int) -> float:
    if hits < AFFINITY_MIN_HITS:
        return 1.0
    ratio = min(1.0, math.log1p(hits) / math.log1p(AFFINITY_FULL_HITS))
    return 1 + (AFFINITY_MAX_BOOST - 1) * ratio


__all__ = [
    "AFFINITY_MAX_BOOST",
    "AFFINITY_MAX_LOOKUP",
    "AFFINITY_MIN_HITS",
    "ChatMemoryAffinityPlugin",
    "affinity_factor",
]
