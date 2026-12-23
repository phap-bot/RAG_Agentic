"""Assemble authorized prompt context and execute one Python agent turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import logging
from typing import Any, Protocol

from rag_agentic.agent.runtime_context import RuntimeContextOptions
from rag_agentic.agent.system_prompt import BuildSystemPromptOptions
from rag_agentic.application.agent_knowledge_scope import (
    agent_knowledge_base_ids_for_engine,
    knowledge_base_scopes_for_prompt,
)
from rag_agentic.application.agent_knowledge_snapshot import (
    AgentKnowledgeBaseRepository,
    AgentKnowledgeBaseSnapshot,
)
from rag_agentic.application.agent_prompt_context import (
    AgentPromptKnowledgeRepository,
    SelectedDocumentMetadataError,
    SelectedDocumentRepository,
    build_agent_knowledge_base_prompt_info,
    resolve_selected_document_prompt_info,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.models.agent import AgentState, SelectedDocumentInfo
from rag_agentic.models.api import Message, Options


logger = logging.getLogger(__name__)


class AgentTurnEngine(Protocol):
    """Turn interface exposed by the existing ReAct AgentLoop."""

    def run_turn(self, messages: Sequence[Message], **kwargs: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class AgentTurnRequest:
    """Resolved caller scope and run settings for one agent turn."""

    messages: Sequence[Message]
    caller_tenant_id: int
    knowledge_base_ids: Sequence[str] = ()
    knowledge_ids: Sequence[str] = ()
    search_targets: Sequence[KnowledgeSearchTarget | None] = ()
    options: Options | None = None
    agent_prompt_options: BuildSystemPromptOptions | None = None
    system_prompt_template: str | None = None
    runtime_context: RuntimeContextOptions | None = None
    runtime_tool_sets: Sequence[Any] = ()
    state: AgentState | None = None
    retain_retrieval_history: bool = False
    session_id: str = ""
    message_id: str = ""


class AgentTurnService:
    """Resolve prompt metadata once and pass it into the ReAct turn runner.

    Search targets and runtime tool sets must already come from the host's
    access-control and tool-composition flow. This service owns only the
    application wiring between that resolved state and ``AgentLoop.run_turn``.
    """

    def __init__(
        self,
        engine: AgentTurnEngine,
        knowledge_bases: AgentKnowledgeBaseRepository,
        prompt_knowledge: AgentPromptKnowledgeRepository,
        selected_documents: SelectedDocumentRepository,
    ) -> None:
        self._engine = engine
        self._knowledge_bases = knowledge_bases
        self._prompt_knowledge = prompt_knowledge
        self._selected_documents = selected_documents

    def run_turn(self, request: AgentTurnRequest, **engine_options: Any) -> Any:
        """Build KB/document context and execute the configured agent loop."""
        prompt_kb_ids, kb_tenants = knowledge_base_scopes_for_prompt(
            request.knowledge_base_ids, request.search_targets
        )
        engine_kb_ids = agent_knowledge_base_ids_for_engine(
            request.knowledge_base_ids, request.search_targets
        )
        snapshot = AgentKnowledgeBaseSnapshot.load(self._knowledge_bases, engine_kb_ids)
        knowledge_bases = build_agent_knowledge_base_prompt_info(
            prompt_kb_ids,
            kb_tenants,
            caller_tenant_id=request.caller_tenant_id,
            snapshot=snapshot,
            knowledge=self._prompt_knowledge,
        )
        selected_documents = self._selected_documents_for_request(request)
        runtime_context = replace(
            request.runtime_context or RuntimeContextOptions(),
            knowledge_bases=knowledge_bases,
            pinned_documents=selected_documents,
        )
        return self._engine.run_turn(
            request.messages,
            state=request.state,
            options=request.options,
            agent_prompt_options=request.agent_prompt_options or BuildSystemPromptOptions(),
            agent_knowledge_bases=knowledge_bases,
            system_prompt_template=request.system_prompt_template,
            runtime_context=runtime_context,
            retain_retrieval_history=request.retain_retrieval_history,
            runtime_tool_sets=request.runtime_tool_sets,
            session_id=request.session_id,
            message_id=request.message_id,
            **engine_options,
        )

    def _selected_documents_for_request(
        self, request: AgentTurnRequest
    ) -> tuple[SelectedDocumentInfo, ...]:
        try:
            return resolve_selected_document_prompt_info(
                request.knowledge_ids,
                caller_tenant_id=request.caller_tenant_id,
                knowledge=self._selected_documents,
            )
        except SelectedDocumentMetadataError:
            logger.warning(
                "selected document metadata unavailable for agent turn session_id=%s",
                request.session_id,
                exc_info=True,
            )
            return ()


__all__ = ["AgentTurnEngine", "AgentTurnRequest", "AgentTurnService"]
