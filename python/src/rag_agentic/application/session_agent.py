"""Coordinate persisted session messages and leases for one agent turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import logging
from typing import Any, Callable

from rag_agentic.application.agent_turn_service import (
    AgentTurnRequest,
    AgentTurnService,
)
from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.session_turn_lease import SessionTurnLeaseCoordinator
from rag_agentic.application.session_turn_messages import SessionTurnMessageService
from rag_agentic.models.api import Message


logger = logging.getLogger(__name__)


class AgentSessionService:
    """Persist the turn shell, acquire session leases, and run the agent service."""

    def __init__(
        self,
        agent_turns: AgentTurnService,
        turn_messages: SessionTurnMessageService,
        *,
        turn_leases: SessionTurnLeaseCoordinator | None = None,
    ) -> None:
        self._agent_turns = agent_turns
        self._turn_messages = turn_messages
        self._turn_leases = turn_leases

    def run_request(
        self,
        context: Any,
        request: AgentTurnRequest,
        *,
        user_content: str | None = None,
        user_message: ConversationMessage | None = None,
        on_turn_ready: Callable[[AgentTurnRequest], None] | None = None,
        **engine_options: Any,
    ) -> Any:
        """Save user and assistant rows before execution and release the lease."""
        if not request.session_id:
            raise ValueError("agent turn requires a session ID")
        messages, user_content = _with_user_content(request.messages, user_content)
        release_turn = None
        run_context = context
        lease_already_held = request.turn_lease_held

        try:
            if self._turn_leases is not None and not lease_already_held:
                self._turn_leases.reject_send_if_rewinding(context, request.session_id)
                run_context, release_turn = self._turn_leases.hold_sandbox_turn(
                    context,
                    request.session_id,
                    request.sandbox_config_id,
                    tenant_id=request.caller_tenant_id,
                )
                lease_already_held = True

            assistant = ConversationMessage(
                id=request.message_id,
                session_id=request.session_id,
                role="assistant",
                content="",
                request_id=request.request_id,
                is_completed=False,
            )
            persisted = self._turn_messages.persist_turn_messages(
                request.session_id,
                user_content,
                request.request_id,
                user_message_id=request.user_message_id,
                user_message=user_message,
                assistant_message=assistant,
            )
            prepared_request = replace(
                request,
                messages=messages,
                message_id=persisted.assistant_message.id,
                user_message_id=persisted.user_message_id,
                turn_lease_held=lease_already_held,
            )
            if on_turn_ready is not None:
                try:
                    on_turn_ready(prepared_request)
                except Exception:
                    self._turn_messages.rollback_persisted_turn(persisted)
                    raise
            return self._agent_turns.run_turn(
                prepared_request,
                context=run_context,
                **engine_options,
            )
        finally:
            if release_turn is not None:
                try:
                    release_turn()
                except Exception:
                    logger.warning(
                        "agent session turn lease release failed session_id=%s",
                        request.session_id,
                        exc_info=True,
                    )


def _with_user_content(
    messages: Sequence[Message], content: str | None
) -> tuple[tuple[Message, ...], str]:
    prepared = list(messages)
    for index in range(len(prepared) - 1, -1, -1):
        message = prepared[index]
        if message.role == "user":
            value = message.content if content is None else content
            if message.content != value:
                prepared[index] = replace(message, content=value)
            return tuple(prepared), value
    raise ValueError("agent turn requires a user message")


__all__ = ["AgentSessionService"]
