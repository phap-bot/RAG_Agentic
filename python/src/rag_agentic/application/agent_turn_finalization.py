"""Persist completed top-level agent turns before their terminal event is published."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Any

from rag_agentic.agent.background import NoticeInbox, SessionRef, acknowledge_persisted_notices
from rag_agentic.agent.engine import AgentTurnResult
from rag_agentic.agent.persist import sanitize_agent_steps_for_storage
from rag_agentic.application.agent_turn_service import AgentTurnRequest
from rag_agentic.application.repository.message import ConversationMessage, MessageRepository


logger = logging.getLogger(__name__)


class AgentTurnFinalizer:
    """Save completed agent state and acknowledge notices after the save succeeds.

    Hosts call this from their terminal-event finalization hook. A suspended or
    incomplete turn remains available for resume and must not be marked complete.
    """

    def __init__(
        self,
        messages: MessageRepository,
        *,
        background_inbox: NoticeInbox | None = None,
    ) -> None:
        self._messages = messages
        self._background_inbox = background_inbox

    def __call__(
        self,
        request: AgentTurnRequest,
        turn: AgentTurnResult,
        *,
        duration_ms: int = 0,
    ) -> None:
        if not request.session_id or not request.message_id:
            raise ValueError("completed agent message requires session and message IDs")
        if not turn.state.is_complete or turn.state.suspended is not None:
            raise ValueError("agent turn finalizer requires a completed, non-suspended turn")

        current = self._messages.get_message(request.session_id, request.message_id)
        if current is None or current.role != "assistant":
            raise LookupError("assistant message not found in session")

        steps = tuple(
            _wire(step) for step in sanitize_agent_steps_for_storage(turn.completion_steps)
        )
        references = tuple(_wire(reference) for reference in turn.state.knowledge_refs)
        usage = _usage_wire(turn)
        completed = ConversationMessage(
            id=current.id,
            session_id=current.session_id,
            role=current.role,
            content=turn.state.final_answer,
            request_id=current.request_id,
            knowledge_references=references,
            is_completed=True,
            run_state="",
            model_id=current.model_id,
            created_at=current.created_at,
            updated_at=datetime.now(timezone.utc),
            is_fallback=current.is_fallback,
            mentioned_items=current.mentioned_items,
            images=current.images,
            attachments=current.attachments,
            channel=current.channel,
            execution_context=current.execution_context,
            knowledge_id=current.knowledge_id,
            agent_steps=steps,
            agent_duration_ms=max(0, duration_ms),
            usage=usage,
        )
        self._messages.update_message(completed)

        persisted = self._messages.get_message(request.session_id, request.message_id)
        if (
            persisted is None
            or not persisted.is_completed
            or persisted.content != turn.state.final_answer
            or persisted.agent_steps != steps
        ):
            raise RuntimeError("agent message completion was not persisted")

        acknowledge_persisted_notices(
            self._background_inbox,
            SessionRef(request.caller_tenant_id, request.session_id),
            turn.completion_steps,
            log=lambda message: logger.warning("%s", message),
        )


def _wire(value: Any) -> Any:
    return value.to_wire() if callable(getattr(value, "to_wire", None)) else value


def _usage_wire(turn: AgentTurnResult) -> dict[str, object]:
    usage = turn.state.turn_usage
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.cached_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cache_miss_tokens": usage.cache_miss_tokens,
        "cache_reported": usage.cache_reported,
        "cache_status": usage.cache_status,
        "context_token_scale": usage.context_token_scale,
    }


__all__ = ["AgentTurnFinalizer"]
