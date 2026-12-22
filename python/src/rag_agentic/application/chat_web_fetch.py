"""Fetch full pages for top reranked web results in KnowledgeQA."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import logging
from typing import Any, Callable

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import EventType, NextPlugin, PluginError, WEB_FETCH

logger = logging.getLogger(__name__)
WEB_FETCH_TIMEOUT_SECONDS = 15
WEB_FETCH_MAX_RUNES = 8000
DEFAULT_WEB_FETCH_TOP_N = 3


class ChatWebFetchPlugin:
    """Replace top reranked web snippets with fetched page text when available."""

    def __init__(
        self,
        event_manager: Any | None,
        fetch_page: Callable[[str, str, float], str],
    ) -> None:
        self._fetch_page = fetch_page
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [WEB_FETCH]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.web_fetch_enabled or not chat_manage.web_search_enabled:
            return next_plugin()

        top_n = (
            chat_manage.web_fetch_top_n
            if chat_manage.web_fetch_top_n > 0
            else DEFAULT_WEB_FETCH_TOP_N
        )
        selected = [
            result for result in chat_manage.rerank_result
            if result.knowledge_source.casefold() == "web_search"
        ][:top_n]
        if not selected:
            return next_plugin()

        def fetch(result):
            if not result.id:
                return result, ""
            return result.id, self._fetch_page(
                chat_manage.web_search_provider_id,
                result.id,
                WEB_FETCH_TIMEOUT_SECONDS,
            )

        workers = min(len(selected), max(1, top_n))
        fetched: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="chat-web-fetch") as pool:
            futures = [pool.submit(fetch, result) for result in selected]
            for future in as_completed(futures, timeout=WEB_FETCH_TIMEOUT_SECONDS + 1):
                try:
                    result_id, content = future.result()
                except Exception:
                    logger.warning("chat web page fetch failed", exc_info=True)
                    continue
                if not content:
                    continue
                if len(content) > WEB_FETCH_MAX_RUNES:
                    content = content[:WEB_FETCH_MAX_RUNES] + "\n...(truncated)"
                fetched[result_id] = content
        chat_manage.rerank_result = [
            replace(result, passage=replace(result.passage, content=fetched[result.id]))
            if result.id in fetched else result
            for result in chat_manage.rerank_result
        ]
        return next_plugin()


__all__ = [
    "DEFAULT_WEB_FETCH_TOP_N",
    "WEB_FETCH_MAX_RUNES",
    "WEB_FETCH_TIMEOUT_SECONDS",
    "ChatWebFetchPlugin",
]
