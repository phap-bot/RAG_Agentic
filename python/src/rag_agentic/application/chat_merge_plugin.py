"""Connect retrieval merge to the event-driven KnowledgeQA pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_merge_history import ChatMergeHistoryTurn
from rag_agentic.application.chat_merge_orchestration import ChatMergeOrchestrator
from rag_agentic.application.chat_pipeline import (
    CHUNK_MERGE,
    EventType,
    NextPlugin,
    PluginError,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource

logger = logging.getLogger(__name__)


class ChatMergePlugin:
    """Run merged retrieval, inject relevant history and update ChatManage."""

    def __init__(
        self,
        event_manager: Any | None,
        orchestrator: ChatMergeOrchestrator,
    ) -> None:
        self._orchestrator = orchestrator
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHUNK_MERGE]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.needs_retrieval():
            return next_plugin()

        try:
            merged = self._orchestrator.merge(
                chat_manage.tenant_id,
                chat_manage.search_result,
                chat_manage.rerank_result,
                rerank_top_k=chat_manage.rerank_top_k,
                history=_merge_history_turns(chat_manage.history),
                query=chat_manage.query,
                rewrite_query=chat_manage.rewrite_query,
            )
        except Exception as exc:
            logger.exception(
                "chat retrieval merge failed session_id=%s", chat_manage.session_id
            )
            return PluginError(
                "Failed to merge search results", "merge_failed", exc
            )

        chat_manage.merge_result = list(merged.references)
        if merged.truncation_candidates is not None:
            chat_manage.record_retrieval_cut("merge", merged.truncation_candidates)
        return next_plugin()


def _merge_history_turns(history: Sequence[Any] | None) -> tuple[ChatMergeHistoryTurn, ...]:
    turns: list[ChatMergeHistoryTurn] = []
    for turn in history or ():
        raw_references = _value(turn, "knowledge_references", ())
        references = tuple(
            hit
            for raw in raw_references or ()
            if (hit := _history_search_hit(raw)) is not None
        )
        turns.append(ChatMergeHistoryTurn(references))
    return tuple(turns)


def _history_search_hit(raw: object) -> SearchHit | None:
    if isinstance(raw, SearchHit):
        return raw
    if not isinstance(raw, Mapping):
        return None
    identifier = str(raw.get("id") or "")
    if not identifier:
        return None
    passage = PassageSource(
        content=str(raw.get("content") or ""),
        chunk_type=str(raw.get("chunk_type") or ""),
    )
    try:
        return SearchHit(
            id=identifier,
            passage=passage,
            score=float(raw.get("score") or 0),
            match_type=int(raw.get("match_type") or 0),
            knowledge_id=str(raw.get("knowledge_id") or ""),
            knowledge_source=str(raw.get("knowledge_source") or ""),
            metadata=(
                raw.get("metadata")
                if isinstance(raw.get("metadata"), Mapping)
                else None
            ),
            chunk_index=int(raw.get("chunk_index") or 0),
            start_at=int(raw.get("start_at") or 0),
            end_at=int(raw.get("end_at") or 0),
            knowledge_title=str(raw.get("knowledge_title") or ""),
            knowledge_filename=str(raw.get("knowledge_filename") or ""),
            chunk_type=str(raw.get("chunk_type") or ""),
            knowledge_base_id=str(raw.get("knowledge_base_id") or ""),
            source_locators=tuple(
                item for item in raw.get("source_locators", ()) if isinstance(item, Mapping)
            ),
            sub_chunk_ids=tuple(raw.get("sub_chunk_id", ()) or ()),
        )
    except (TypeError, ValueError):
        logger.warning("skipping malformed historical knowledge reference id=%s", identifier)
        return None


def _value(source: object, name: str, default: Any) -> Any:
    if isinstance(source, Mapping):
        return source.get(name, default)
    return getattr(source, name, default)


__all__ = ["ChatMergePlugin"]
