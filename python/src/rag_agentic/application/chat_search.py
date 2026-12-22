"""Knowledge and web recall stage for the chat pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable, Sequence

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import (
    CHUNK_SEARCH,
    ERR_SEARCH,
    ERR_SEARCH_NOTHING,
    EventType,
    NextPlugin,
    PluginError,
)
from rag_agentic.application.knowledge_search import SearchParams
from rag_agentic.application.knowledge_search_access import KnowledgeSearchAuthorizationContext
from rag_agentic.application.knowledge_search_service import KnowledgeSearchService, SearchHit

logger = logging.getLogger(__name__)
WebSearch = Callable[[str, ChatManage], Sequence[SearchHit]]


class ChatSearchPlugin:
    """Run scoped hybrid recall for every target, alongside optional web search."""

    def __init__(
        self,
        event_manager: Any | None,
        search_service: KnowledgeSearchService,
        *,
        web_search: WebSearch | None = None,
        authorization_context_for: Callable[[ChatManage], KnowledgeSearchAuthorizationContext | None] | None = None,
    ) -> None:
        self._search_service = search_service
        self._web_search = web_search
        self._authorization_context_for = authorization_context_for
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHUNK_SEARCH]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        targets = [target for target in chat_manage.search_targets if target is not None]
        if not targets and not chat_manage.web_search_enabled:
            return ERR_SEARCH_NOTHING

        query = (chat_manage.rewrite_query or chat_manage.query).strip()
        authorization = (
            self._authorization_context_for(chat_manage)
            if self._authorization_context_for is not None
            else None
        )

        def search_target(target) -> Sequence[SearchHit]:
            if not target.knowledge_base_id:
                return ()
            vector_threshold, keyword_threshold = target.recall_thresholds(
                chat_manage.vector_threshold, chat_manage.keyword_threshold
            )
            params = SearchParams(
                query_text=query,
                vector_threshold=vector_threshold,
                keyword_threshold=keyword_threshold,
                match_count=chat_manage.embedding_top_k,
                disable_keywords_match=chat_manage.disable_keywords_match,
                disable_vector_match=chat_manage.disable_vector_match,
                knowledge_ids=(
                    target.knowledge_ids if target.target_type == "knowledge" else ()
                ),
                tag_ids=target.tag_ids,
                scope_tag_ids=target.scope_tag_ids,
                skip_context_enrichment=True,
            )
            result = self._search_service.search(
                target.tenant_id or chat_manage.tenant_id,
                target.knowledge_base_id,
                params,
                model_tenant_id=chat_manage.tenant_id,
                cancellation_event=chat_manage.cancellation_event,
                authorization_context=authorization,
            )
            return result.results

        def search_web() -> Sequence[SearchHit]:
            if not chat_manage.web_search_enabled or self._web_search is None:
                return ()
            return self._web_search(query, chat_manage)

        jobs = [("kb", target) for target in targets]
        if chat_manage.web_search_enabled:
            jobs.append(("web", None))
        if not jobs:
            return ERR_SEARCH_NOTHING

        results: list[SearchHit] = []
        errors: list[BaseException] = []
        with ThreadPoolExecutor(max_workers=min(len(jobs), 16), thread_name_prefix="chat-search") as pool:
            futures = {
                pool.submit(search_target, target) if kind == "kb" else pool.submit(search_web): kind
                for kind, target in jobs
            }
            for future in as_completed(futures):
                try:
                    results.extend(future.result())
                except Exception as exc:
                    errors.append(exc)
                    logger.warning("chat %s search failed", futures[future], exc_info=True)

        if (
            chat_manage.enable_query_expansion
            and targets
            and len(results) < max(1, chat_manage.embedding_top_k)
        ):
            try:
                results.extend(
                    self._search_service.expand_low_recall(
                        current_result_count=len(results),
                        rewrite_query=query,
                        original_query=chat_manage.query,
                        targets=targets,
                        embedding_top_k=chat_manage.embedding_top_k,
                        rerank_top_k=chat_manage.rerank_top_k,
                        vector_threshold=chat_manage.vector_threshold,
                        keyword_threshold=chat_manage.keyword_threshold,
                        enabled=True,
                        disable_keywords_match=chat_manage.disable_keywords_match,
                        cancellation_event=chat_manage.cancellation_event,
                        authorization_context=authorization,
                    )
                )
            except Exception:
                logger.warning("chat low-recall query expansion failed", exc_info=True)

        chat_manage.search_result = results
        if results:
            return next_plugin()
        if errors:
            return ERR_SEARCH.with_error(errors[0])
        return ERR_SEARCH_NOTHING


__all__ = ["ChatSearchPlugin", "WebSearch"]
