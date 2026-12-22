"""Own the session boundary for one KnowledgeQA turn."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from rag_agentic.application.knowledge_qa_orchestration import (
    KnowledgeQARunResult,
    KnowledgeQARunner,
)
from rag_agentic.application.knowledge_qa_request import (
    KnowledgeQASetupDependencies,
    KnowledgeQASetupRequest,
    KnowledgeQASetupSettings,
)
from rag_agentic.application.repository.message import ConversationMessage
from rag_agentic.application.session_turn_lease import SessionTurnLeaseCoordinator
from rag_agentic.application.session_turn_messages import SessionTurnMessageService


class KnowledgeQASessionService:
    """Coordinate lease, turn rows, request setup, and QA pipeline dispatch."""

    def __init__(
        self,
        runner: KnowledgeQARunner,
        turn_messages: SessionTurnMessageService,
        *,
        turn_leases: SessionTurnLeaseCoordinator | None = None,
    ) -> None:
        self._runner = runner
        self._turn_messages = turn_messages
        self._turn_leases = turn_leases

    def run_request(
        self,
        context: Any,
        request: KnowledgeQASetupRequest,
        settings: KnowledgeQASetupSettings,
        dependencies: KnowledgeQASetupDependencies,
        *,
        user_content: str | None = None,
        user_message: ConversationMessage | None = None,
    ) -> KnowledgeQARunResult:
        """Persist the turn shell before dispatch and release leases reliably."""
        run_context = context
        release_turn = None
        lease_already_held = request.turn_lease_held
        if self._turn_leases is not None and not lease_already_held:
            self._turn_leases.reject_send_if_rewinding(context, request.session_id)
            agent_config = request.agent.get("config", {}) if request.agent else {}
            config_id = (
                str(agent_config.get("sandbox_config_id") or "")
                if isinstance(agent_config, Mapping)
                else ""
            )
            run_context, release_turn = self._turn_leases.hold_sandbox_turn(
                context,
                request.session_id,
                config_id,
                tenant_id=request.effective_tenant_id or request.session_tenant_id,
            )
            lease_already_held = True

        try:
            assistant = ConversationMessage(
                id=request.assistant_message_id,
                session_id=request.session_id,
                role="assistant",
                content="",
                request_id=request.request_id,
                is_completed=False,
            )
            persisted = self._turn_messages.persist_turn_messages(
                request.session_id,
                request.query if user_content is None else user_content,
                request.request_id,
                user_message_id=request.user_message_id,
                user_message=user_message,
                assistant_message=assistant,
            )
            prepared_request = replace(
                request,
                user_message_id=persisted.user_message_id,
                assistant_message_id=persisted.assistant_message.id,
                turn_lease_held=lease_already_held,
            )
            return self._runner.run_request(
                run_context,
                prepared_request,
                settings,
                dependencies,
            )
        finally:
            if release_turn is not None:
                release_turn()


__all__ = ["KnowledgeQASessionService"]
