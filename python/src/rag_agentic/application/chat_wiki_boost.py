"""Prefer synthesized wiki pages when rerank results come from a wiki KB."""

from __future__ import annotations

from dataclasses import replace
import logging
from typing import Any, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import CHUNK_RERANK, EventType, NextPlugin, PluginError

logger = logging.getLogger(__name__)
WIKI_BOOST_FACTOR = 1.3
WIKI_PAGE_CHUNK_TYPE = "wiki_page"


class WikiKnowledgeBaseReader(Protocol):
    def get_knowledge_base_by_id_only(self, knowledge_base_id: str) -> Any: ...


class ChatWikiBoostPlugin:
    """Apply Go's wiki score multiplier after normal reranking succeeds."""

    def __init__(self, event_manager: Any | None, knowledge_base_service: WikiKnowledgeBaseReader | None) -> None:
        self._knowledge_base_service = knowledge_base_service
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
        if error is not None or self._knowledge_base_service is None:
            return error
        if not any(result.chunk_type == WIKI_PAGE_CHUNK_TYPE for result in chat_manage.rerank_result):
            return None

        has_wiki_kb = False
        checked: set[str] = set()
        for target in chat_manage.search_targets:
            if target is None or not target.knowledge_base_id or target.knowledge_base_id in checked:
                continue
            checked.add(target.knowledge_base_id)
            try:
                knowledge_base = self._knowledge_base_service.get_knowledge_base_by_id_only(
                    target.knowledge_base_id
                )
            except Exception:
                continue
            if knowledge_base is not None and _wiki_enabled(knowledge_base):
                has_wiki_kb = True
                break
        if not has_wiki_kb:
            return None

        chat_manage.rerank_result = [
            replace(result, score=result.score * WIKI_BOOST_FACTOR)
            if result.chunk_type == WIKI_PAGE_CHUNK_TYPE else result
            for result in chat_manage.rerank_result
        ]
        chat_manage.rerank_result.sort(key=lambda result: result.score, reverse=True)
        return None


def _wiki_enabled(knowledge_base: Any) -> bool:
    if isinstance(knowledge_base, dict):
        return bool(knowledge_base.get("wiki_enabled", knowledge_base.get("is_wiki_enabled", False)))
    value = getattr(knowledge_base, "wiki_enabled", None)
    if value is not None:
        return bool(value)
    method = getattr(knowledge_base, "is_wiki_enabled", None)
    return bool(method()) if callable(method) else False


__all__ = ["WIKI_BOOST_FACTOR", "WIKI_PAGE_CHUNK_TYPE", "ChatWikiBoostPlugin"]
