"""Run chat chunk retrieval and graph entity retrieval concurrently."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_merge_deduplication import deduplicate_chat_results
from rag_agentic.application.chat_pipeline import (
    CHUNK_SEARCH_PARALLEL,
    ENTITY_SEARCH,
    ERR_SEARCH_NOTHING,
    EventType,
    NextPlugin,
    PluginError,
)

SearchStage = Callable[[Any, EventType, ChatManage], PluginError | None]


class ChatSearchParallelPlugin:
    """Compose existing chunk and entity search stages without shared writes."""

    def __init__(
        self,
        event_manager: Any | None,
        chunk_search: SearchStage,
        entity_search: SearchStage,
    ) -> None:
        self._chunk_search = chunk_search
        self._entity_search = entity_search
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHUNK_SEARCH_PARALLEL]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.needs_retrieval():
            return next_plugin()

        chunk_state = chat_manage.clone()
        chunk_state.search_result = []
        chunk_state.cancellation_event = chat_manage.cancellation_event
        entity_state = chat_manage.clone()
        entity_state.search_result = []
        entity_state.cancellation_event = chat_manage.cancellation_event

        def run_chunk():
            return self._chunk_search(context, "chunk_search", chunk_state)

        def run_entity():
            if not chat_manage.entity:
                return None
            return self._entity_search(context, ENTITY_SEARCH, entity_state)

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="chat-retrieval") as pool:
            chunk_future = pool.submit(run_chunk)
            entity_future = pool.submit(run_entity)
            errors: dict[str, PluginError] = {}
            for name, future in (("chunk_search", chunk_future), ("entity_search", entity_future)):
                try:
                    error = future.result()
                except Exception as exc:
                    error = PluginError("Failed to search knowledge base", "search_failed", exc)
                if error is not None and error is not ERR_SEARCH_NOTHING:
                    errors[name] = error

        chat_manage.search_result = list(
            deduplicate_chat_results([*chunk_state.search_result, *entity_state.search_result])
        )
        if chat_manage.search_result:
            return next_plugin()
        if "chunk_search" in errors:
            return errors["chunk_search"]
        return ERR_SEARCH_NOTHING


__all__ = ["ChatSearchParallelPlugin", "SearchStage"]
