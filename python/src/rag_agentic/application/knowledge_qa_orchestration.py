"""Plan and run a knowledge QA pipeline from the shared chat request state.

Ports the request-level branch and event assembly in
``sessionService.KnowledgeQA``. Resolving sessions, model ownership, KB
authorization, and persisted turn leases stays at the HTTP/session adapter
boundary; this module starts after those values have been resolved into
``ChatManage``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.knowledge_qa_request import (
    KnowledgeQABuildResult,
    KnowledgeQASetupDependencies,
    KnowledgeQASetupRequest,
    KnowledgeQASetupSettings,
    build_knowledge_qa_chat_manage,
)
from rag_agentic.application.chat_pipeline import (
    CHAT_COMPLETION_STREAM,
    CHUNK_MERGE,
    CHUNK_RERANK,
    CHUNK_SEARCH_PARALLEL,
    DATA_ANALYSIS,
    FILTER_TOP_K,
    INTO_CHAT_MESSAGE,
    LOAD_HISTORY,
    MEMORY_RECALL,
    QUERY_UNDERSTAND,
    WEB_FETCH,
    EventManager,
    EventType,
    PluginError,
    PipelineBuilder,
    ChatPipelinePlugin,
)
from rag_agentic.application.query_understanding import (
    build_conversation_attachment_prompt,
)
from rag_agentic.application.session_turn_lease import SessionTurnLeaseCoordinator


@dataclass(frozen=True, slots=True)
class KnowledgeQAPipelinePlan:
    """Resolved ordered stages and branch metadata for one chat turn."""

    stages: tuple[EventType, ...]
    has_knowledge_scope: bool
    uses_retrieval: bool


@dataclass(frozen=True, slots=True)
class KnowledgeQARunResult:
    """Resolved request state and the plugin pipeline outcome."""

    setup: KnowledgeQABuildResult
    plugin_error: PluginError | None


@dataclass(frozen=True, slots=True)
class KnowledgeQAPipelinePlugins:
    """Explicit dependency-injected plugin set for one KnowledgeQA runtime.

    The complete plugin set covers history, pure chat, and retrieval branches.
    Web fetch and data analysis are registered even when a deployment does not
    enable them; their stages are selected per request. Registration order is
    kept here so the host cannot accidentally omit a core RAG stage.
    """

    load_history: ChatPipelinePlugin
    memory_recall: ChatPipelinePlugin
    query_understanding: ChatPipelinePlugin
    chunk_search_parallel: ChatPipelinePlugin
    rerank: ChatPipelinePlugin
    web_fetch: ChatPipelinePlugin
    merge: ChatPipelinePlugin
    filter_top_k: ChatPipelinePlugin
    data_analysis: ChatPipelinePlugin
    into_chat_message: ChatPipelinePlugin
    completion_stream: ChatPipelinePlugin

    def __post_init__(self) -> None:
        expected = (
            ("load_history", LOAD_HISTORY),
            ("memory_recall", MEMORY_RECALL),
            ("query_understanding", QUERY_UNDERSTAND),
            ("chunk_search_parallel", CHUNK_SEARCH_PARALLEL),
            ("rerank", CHUNK_RERANK),
            ("web_fetch", WEB_FETCH),
            ("merge", CHUNK_MERGE),
            ("filter_top_k", FILTER_TOP_K),
            ("data_analysis", DATA_ANALYSIS),
            ("into_chat_message", INTO_CHAT_MESSAGE),
            ("completion_stream", CHAT_COMPLETION_STREAM),
        )
        for field_name, event_type in expected:
            plugin = getattr(self, field_name)
            if event_type not in plugin.activation_events():
                raise ValueError(
                    f"KnowledgeQA plugin {field_name!r} does not handle event "
                    f"{event_type!r}"
                )

    def ordered(self) -> tuple[ChatPipelinePlugin, ...]:
        return (
            self.load_history,
            self.memory_recall,
            self.query_understanding,
            self.chunk_search_parallel,
            self.rerank,
            self.web_fetch,
            self.merge,
            self.filter_top_k,
            self.data_analysis,
            self.into_chat_message,
            self.completion_stream,
        )


def has_knowledge_retrieval_scope(chat_manage: ChatManage) -> bool:
    """Match Go's scope check, including tag-only SearchTargets."""
    if any(chat_manage.knowledge_base_ids) or any(chat_manage.knowledge_ids):
        return True

    for target in chat_manage.search_targets:
        if target is None:
            continue

        def value(name: str, default: Any = None) -> Any:
            if isinstance(target, Mapping):
                return target.get(name, default)
            return getattr(target, name, default)

        knowledge_base_id = value("knowledge_base_id", "")
        if not knowledge_base_id:
            continue
        target_type = value("target_type", value("type", ""))
        if (
            target_type == "knowledge_base"
            or bool(value("knowledge_ids", ()))
            or bool(value("tag_ids", ()))
            or bool(value("scope_tag_ids", ()))
        ):
            return True
    return False


def _pure_chat_content(chat_manage: ChatManage) -> str:
    """Assemble the user body for Go's no-retrieval branch."""
    content = chat_manage.query
    if chat_manage.image_description and not chat_manage.chat_model_supports_vision:
        content += "\n\n[用户上传图片内容]\n" + chat_manage.image_description
    if chat_manage.quoted_context:
        content += "\n\n" + chat_manage.quoted_context
    if chat_manage.attachments:
        content += build_conversation_attachment_prompt(chat_manage.attachments)
    return content


def build_knowledge_qa_plan(chat_manage: ChatManage) -> KnowledgeQAPipelinePlan:
    """Build Go's pure-chat or RAG event sequence from resolved request data."""
    has_scope = has_knowledge_retrieval_scope(chat_manage)
    uses_retrieval = has_scope or chat_manage.web_search_enabled
    builder = PipelineBuilder().add_if(chat_manage.max_rounds > 0, LOAD_HISTORY)

    if not uses_retrieval:
        chat_manage.user_content = _pure_chat_content(chat_manage)
        stages = builder.add(MEMORY_RECALL, CHAT_COMPLETION_STREAM).build()
    else:
        builder.add(MEMORY_RECALL, QUERY_UNDERSTAND, CHUNK_SEARCH_PARALLEL, CHUNK_RERANK)
        builder.add_if(chat_manage.web_search_enabled, WEB_FETCH)
        builder.add(CHUNK_MERGE, FILTER_TOP_K)
        builder.add_if(chat_manage.data_analysis_enabled, DATA_ANALYSIS)
        stages = builder.add(INTO_CHAT_MESSAGE, CHAT_COMPLETION_STREAM).build()

    return KnowledgeQAPipelinePlan(tuple(stages), has_scope, uses_retrieval)


class KnowledgeQARunner:
    """Execute a resolved plan through the registered plugin manager."""

    def __init__(
        self,
        event_manager: EventManager,
        *,
        emit_references: Callable[[Any, ChatManage], None] | None = None,
        fallback_handler: Callable[[Any, ChatManage], None] | None = None,
        turn_lease_coordinator: SessionTurnLeaseCoordinator | None = None,
    ) -> None:
        self._event_manager = event_manager
        self._emit_references = emit_references
        self._fallback_handler = fallback_handler
        self._turn_lease_coordinator = turn_lease_coordinator

    def run(
        self,
        context: Any,
        chat_manage: ChatManage,
        *,
        on_search_nothing: Callable[[Any, ChatManage], None] | None = None,
    ) -> PluginError | None:
        """Plan and dispatch the turn, preserving cancellation/fallback order."""
        plan = build_knowledge_qa_plan(chat_manage)

        def before_stage(
            stage_context: Any, event_type: EventType, state: ChatManage
        ) -> None:
            if event_type == CHAT_COMPLETION_STREAM and self._emit_references:
                self._emit_references(stage_context, state)

        fallback_handler = (
            on_search_nothing
            if on_search_nothing is not None
            else self._fallback_handler
        )
        return self._event_manager.trigger_pipeline(
            context,
            plan.stages,
            chat_manage,
            cancellation_event=chat_manage.cancellation_event,
            before_stage=before_stage,
            on_search_nothing=fallback_handler,
        )

    def run_request(
        self,
        context: Any,
        request: KnowledgeQASetupRequest,
        settings: KnowledgeQASetupSettings,
        dependencies: KnowledgeQASetupDependencies,
        *,
        on_search_nothing: Callable[[Any, ChatManage], None] | None = None,
    ) -> KnowledgeQARunResult:
        """Resolve request setup, then execute the same registered QA pipeline."""
        release_turn: Callable[[], None] | None = None
        run_context = context
        coordinator = self._turn_lease_coordinator
        if coordinator is not None and not request.turn_lease_held:
            coordinator.reject_send_if_rewinding(context, request.session_id)
            agent_config = request.agent.get("config", {}) if request.agent else {}
            sandbox_config_id = (
                str(agent_config.get("sandbox_config_id") or "")
                if isinstance(agent_config, Mapping)
                else ""
            )
            run_context, release_turn = coordinator.hold_sandbox_turn(
                context,
                request.session_id,
                sandbox_config_id,
                tenant_id=request.effective_tenant_id or request.session_tenant_id,
            )
        try:
            setup = build_knowledge_qa_chat_manage(request, settings, dependencies)
            plugin_error = self.run(
                run_context,
                setup.chat_manage,
                on_search_nothing=on_search_nothing,
            )
            return KnowledgeQARunResult(setup, plugin_error)
        finally:
            if release_turn is not None:
                release_turn()


def compose_knowledge_qa_runner(
    plugins: KnowledgeQAPipelinePlugins,
    *,
    emit_references: Callable[[Any, ChatManage], None] | None = None,
    fallback_handler: Callable[[Any, ChatManage], None] | None = None,
    turn_lease_coordinator: SessionTurnLeaseCoordinator | None = None,
) -> KnowledgeQARunner:
    """Register the injected plugin set and return a runnable QA pipeline."""
    manager = EventManager()
    for plugin in plugins.ordered():
        manager.register(plugin)
    return KnowledgeQARunner(
        manager,
        emit_references=emit_references,
        fallback_handler=fallback_handler,
        turn_lease_coordinator=turn_lease_coordinator,
    )


__all__ = [
    "KnowledgeQAPipelinePlan",
    "KnowledgeQAPipelinePlugins",
    "KnowledgeQARunResult",
    "KnowledgeQARunner",
    "build_knowledge_qa_plan",
    "compose_knowledge_qa_runner",
    "has_knowledge_retrieval_scope",
]
