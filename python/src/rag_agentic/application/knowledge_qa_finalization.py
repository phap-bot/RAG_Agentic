"""Persist a completed KnowledgeQA answer before publishing its terminal event."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.repository.message import ConversationMessage, MessageRepository


class CompletedTurnMemoryEffects(Protocol):
    def after_assistant_message_saved(
        self,
        scope: Any,
        session_id: str,
        message_id: str,
        chat_model_id: str,
        references: Sequence[object],
        *,
        language: str = "",
    ) -> None: ...


class CompletedTurnConversationHistoryEffects(Protocol):
    def index_completed_turn(
        self,
        tenant_id: int,
        user_query: str,
        assistant_answer: str,
        message_id: str,
        session_id: str,
    ) -> bool: ...


class KnowledgeQATurnFinalizer:
    """Update the assistant row and then run best-effort memory effects."""

    def __init__(
        self,
        messages: MessageRepository,
        memory_effects: CompletedTurnMemoryEffects | None = None,
        *,
        conversation_history: CompletedTurnConversationHistoryEffects | None = None,
    ) -> None:
        self._messages = messages
        self._memory_effects = memory_effects
        self._conversation_history = conversation_history

    def __call__(self, chat: ChatManage, event: ChatCompletionStreamEvent) -> None:
        if event.type != "final_answer" or not event.done:
            raise ValueError("KnowledgeQA finalizer requires a terminal answer event")
        if not chat.session_id or not chat.message_id:
            raise ValueError("completed assistant message requires session and message IDs")
        current = self._messages.get_message(chat.session_id, chat.message_id)
        if current is None or current.role != "assistant":
            raise LookupError("assistant message not found in session")

        references = tuple(_search_result_wire(result) for result in chat.merge_result)
        completed = ConversationMessage(
            id=current.id,
            session_id=current.session_id,
            role=current.role,
            content=event.content,
            request_id=current.request_id,
            knowledge_references=references,
            is_completed=True,
            is_fallback=event.data.get("is_fallback") is True,
            run_state="",
            model_id=chat.chat_model_id,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
        )
        self._messages.update_message(completed)
        persisted = self._messages.get_message(chat.session_id, chat.message_id)
        if (
            persisted is None
            or not persisted.is_completed
            or persisted.content != event.content
            or persisted.is_fallback != (event.data.get("is_fallback") is True)
        ):
            raise RuntimeError("assistant message completion was not persisted")

        if self._conversation_history is not None:
            self._conversation_history.index_completed_turn(
                chat.tenant_id,
                chat.query,
                event.content,
                chat.message_id,
                chat.session_id,
            )

        if self._memory_effects is not None and chat.memory_scope is not None:
            self._memory_effects.after_assistant_message_saved(
                chat.memory_scope,
                chat.session_id,
                chat.message_id,
                chat.chat_model_id,
                references,
                language=chat.language,
            )


def publish_fallback_answer(
    chat: ChatManage,
    content: str,
    emit_event: Callable[[Any, ChatCompletionStreamEvent], None],
    *,
    finalize_turn: Callable[[ChatManage, ChatCompletionStreamEvent], None] | None = None,
) -> ChatCompletionStreamEvent:
    """Persist then publish a Go-compatible terminal fallback answer event.

    ``on_search_nothing`` handlers call this after selecting fixed or model
    fallback content. Finalization runs before emission so a successful
    terminal event always describes a persisted assistant turn.
    """
    event = ChatCompletionStreamEvent(
        id=f"fallback-{uuid4()}",
        type="final_answer",
        session_id=chat.session_id,
        content=content,
        done=True,
        data={"is_fallback": True},
    )
    chat.chat_response = {"content": content}
    if finalize_turn is not None:
        finalize_turn(chat, event)
    if chat.event_bus is not None:
        emit_event(chat.event_bus, event)
    return event


def _value(result: object, name: str, default: Any = None) -> Any:
    if isinstance(result, Mapping):
        return result.get(name, default)
    return getattr(result, name, default)


def _search_result_wire(result: object) -> Mapping[str, object]:
    passage = _value(result, "passage")
    raw_metadata = _value(result, "metadata", {})
    source_locators = _value(result, "source_locators", ())
    matched_images = _value(result, "matched_images", ())
    title = str(_value(result, "knowledge_title", "") or "")
    filename = str(_value(result, "knowledge_filename", "") or "")
    return {
        "id": str(_value(result, "id", "") or ""),
        "content": str(_value(passage, "content", "") or ""),
        "knowledge_id": str(_value(result, "knowledge_id", "") or ""),
        "knowledge_base_id": str(_value(result, "knowledge_base_id", "") or ""),
        "knowledge_title": title or filename,
        "knowledge_filename": filename,
        "knowledge_source": str(_value(result, "knowledge_source", "") or ""),
        "chunk_index": int(_value(result, "chunk_index", 0) or 0),
        "start_at": int(_value(result, "start_at", 0) or 0),
        "end_at": int(_value(result, "end_at", 0) or 0),
        "score": float(_value(result, "score", 0) or 0),
        "match_type": int(_value(result, "match_type", 0) or 0),
        "chunk_type": str(_value(result, "chunk_type", "") or ""),
        "parent_chunk_id": str(_value(result, "parent_chunk_id", "") or ""),
        "matched_content": str(_value(result, "matched_content", "") or ""),
        "metadata": dict(raw_metadata) if isinstance(raw_metadata, Mapping) else {},
        "source_locators": [dict(item) for item in source_locators if isinstance(item, Mapping)],
        "matched_images": [dict(item) for item in matched_images if isinstance(item, Mapping)],
        "sub_chunk_id": list(_value(result, "sub_chunk_ids", ()) or ()),
    }


__all__ = ["KnowledgeQATurnFinalizer", "publish_fallback_answer"]
