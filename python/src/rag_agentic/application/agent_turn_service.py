"""Assemble authorized prompt context and execute one Python agent turn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import logging
from typing import Any, Callable, Protocol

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
from rag_agentic.application.agent_attachment_resolution import (
    TemporaryDocumentLookup,
    resolve_session_attachment_urls,
)
from rag_agentic.application.agent_attachment_staging import AgentAttachmentStager
from rag_agentic.application.agent_prompt_context import (
    AgentPromptKnowledgeRepository,
    SelectedDocumentMetadataError,
    SelectedDocumentRepository,
    build_agent_knowledge_base_prompt_info,
    resolve_selected_document_prompt_info,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.query_understanding import (
    ConversationAttachment,
    StagedAgentAttachment,
    build_agent_attachment_prompt,
    build_sandbox_attachments_prompt,
)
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
    image_urls: Sequence[str] = ()
    image_description: str = ""
    model_supports_vision: bool = False
    quoted_context: str = ""
    attachments: Sequence[ConversationAttachment] = ()
    staged_attachments: Sequence[StagedAgentAttachment] = ()
    session_id: str = ""
    sandbox_config_id: str = ""
    message_id: str = ""
    request_id: str = ""
    user_message_id: str = ""
    turn_lease_held: bool = False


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
        *,
        image_describer: Callable[[Sequence[str]], Sequence[str]] | None = None,
        temporary_documents: TemporaryDocumentLookup | None = None,
        attachment_stager: AgentAttachmentStager | None = None,
        turn_finalizer: Callable[[AgentTurnRequest, Any], None] | None = None,
    ) -> None:
        self._engine = engine
        self._knowledge_bases = knowledge_bases
        self._prompt_knowledge = prompt_knowledge
        self._selected_documents = selected_documents
        self._image_describer = image_describer
        self._temporary_documents = temporary_documents
        self._attachment_stager = attachment_stager
        self._turn_finalizer = turn_finalizer

    def run_turn(self, request: AgentTurnRequest, **engine_options: Any) -> Any:
        """Build KB/document context and execute the configured agent loop."""
        context = engine_options.pop("context", None)
        if self._turn_finalizer is not None:
            existing_before_complete = engine_options.pop("before_complete", None)

            def before_complete(turn: Any) -> None:
                if existing_before_complete is not None:
                    existing_before_complete(turn)
                self._turn_finalizer(request, turn)

            engine_options["before_complete"] = before_complete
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
        attachments = request.attachments
        parsed_text_by_resource_ref = {}
        if self._temporary_documents is not None:
            resolved_attachments = resolve_session_attachment_urls(
                request.caller_tenant_id,
                attachments,
                self._temporary_documents,
            )
            attachments = resolved_attachments.attachments
            parsed_text_by_resource_ref = resolved_attachments.parsed_text_by_resource_ref or {}
        agent_prompt_options = request.agent_prompt_options or BuildSystemPromptOptions()
        staged_attachments = request.staged_attachments
        if self._attachment_stager is not None:
            layout = agent_prompt_options.workspace_layout
            staged_attachments = self._attachment_stager.stage(
                request.session_id,
                layout.input_dir,
                attachments,
                parsed_text_by_resource_ref,
                context=context,
                tenant_id=request.caller_tenant_id,
                sandbox_config_id=request.sandbox_config_id,
            )
        messages = _prepare_agent_messages(
            request.messages,
            request.image_urls,
            request.image_description,
            request.model_supports_vision,
            self._image_describer,
            request.quoted_context,
            attachments,
            staged_attachments,
            agent_prompt_options.workspace_layout,
        )
        runtime_context = replace(
            request.runtime_context or RuntimeContextOptions(),
            knowledge_bases=knowledge_bases,
            pinned_documents=selected_documents,
        )
        return self._engine.run_turn(
            messages,
            state=request.state,
            options=request.options,
            agent_prompt_options=agent_prompt_options,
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


def _prepare_agent_messages(
    messages: Sequence[Message],
    image_urls: Sequence[str],
    image_description: str,
    model_supports_vision: bool,
    describe_images: Callable[[Sequence[str]], Sequence[str]] | None,
    quoted_context: str = "",
    attachments: Sequence[ConversationAttachment] = (),
    staged_attachments: Sequence[StagedAgentAttachment] = (),
    workspace_layout: Any = None,
) -> Sequence[Message]:
    """Match Go's agent input rule for vision and text-only chat models."""
    user_index = next(
        (index for index in range(len(messages) - 1, -1, -1) if messages[index].role == "user"),
        None,
    )
    if user_index is None:
        return messages

    user = messages[user_index]
    if image_urls and model_supports_vision:
        prepared = replace(user, images=list(image_urls))
    else:
        description = image_description.strip()
        if not description and image_urls and describe_images is not None:
            try:
                descriptions = describe_images(image_urls)
            except Exception:
                logger.warning("failed to describe uploaded agent images", exc_info=True)
                descriptions = ()
            description = "\n".join(
                item.strip() for item in descriptions if isinstance(item, str) and item.strip()
            )
        content = user.content
        if description:
            content += "\n\n[用户上传图片内容]\n" + description
        prepared = replace(user, content=content, images=[])

    content = prepared.content
    if quoted_context:
        content += "\n\n" + quoted_context
    if attachments:
        content += build_agent_attachment_prompt(attachments)
    if staged_attachments:
        content += build_sandbox_attachments_prompt(staged_attachments, workspace_layout)
    if content != prepared.content:
        prepared = replace(prepared, content=content)

    result = list(messages)
    result[user_index] = prepared
    return tuple(result)


__all__ = ["AgentTurnEngine", "AgentTurnRequest", "AgentTurnService"]
