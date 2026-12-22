"""Shared request, intermediate state, and runtime context for chat pipelines.

This is the Python counterpart of ``internal/types/chat_manage.go``. Fields
stay flat on :class:`ChatManage` to match Go's embedded structs and keep plugin
code direct, while the three dataclasses document which lifecycle owns them.
Service handles and pipeline outputs are intentionally typed as ``Any`` until
their respective Python units have been migrated.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
from threading import Event
from typing import Any

from rag_agentic.models.memory import MemoryScope


@dataclass(frozen=True, slots=True)
class RetrievalTruncation:
    """First ranked retrieval stage that dropped candidate passages."""

    stage: str
    candidates: int


@dataclass
class PipelineRequest:
    """Request-scoped inputs resolved before pipeline execution."""

    session_id: str = ""
    user_id: str = ""
    query: str = ""
    max_rounds: int = 0
    knowledge_base_ids: list[str] = field(default_factory=list)
    knowledge_ids: list[str] = field(default_factory=list)
    search_targets: list[Any] = field(default_factory=list)
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    embedding_top_k: int = 0
    vector_database: str = ""
    disable_vector_match: bool = False
    disable_keywords_match: bool = False
    parent_slot_aggregation: bool = False
    query_image: bytes = b""
    query_image_media_type: str = ""
    rerank_model_id: str = ""
    rerank_top_k: int = 0
    rerank_threshold: float = 0.0
    chat_model_tenant_id: int = 0
    chat_model_id: str = ""
    summary_config: Any = None
    fallback_strategy: Any = None
    fallback_response: str = ""
    fallback_prompt: str = ""
    citation_enabled: bool | None = None
    enable_rewrite: bool = False
    enable_query_expansion: bool = False
    rewrite_prompt_system: str = ""
    rewrite_prompt_user: str = ""
    query_understand_model_id: str = ""
    faq_priority_enabled: bool = False
    faq_direct_answer_threshold: float = 0.0
    faq_score_boost: float = 0.0
    data_analysis_enabled: bool = False
    images: list[str] = field(default_factory=list)
    vlm_model_id: str = ""
    chat_model_supports_vision: bool = False
    attachments: list[Any] = field(default_factory=list)
    intent_prompt_overrides: dict[str, str] = field(default_factory=dict)
    tenant_id: int = 0
    web_search_enabled: bool = False
    web_search_provider_id: str = ""
    web_search_max_results: int = 0
    web_fetch_enabled: bool = False
    web_fetch_top_n: int = 0
    language: str = ""
    # Python locale is used by the history renderer; Go resolves this in its
    # message service rather than storing it directly on PipelineRequest.
    locale: str = "en-US"
    # Identity-owned memory always uses the caller workspace even when an
    # agent executes retrieval under another tenant.
    memory_scope: MemoryScope | None = None

    def citations_enabled(self) -> bool:
        """Match Go's nil-means-enabled behavior for older requests."""
        return self.citation_enabled is not False

    def chat_model_context_tenant_id(self) -> int | None:
        """Return the tenant scope for chat model lookup, if authorized."""
        return self.chat_model_tenant_id or None


@dataclass
class PipelineState:
    """Mutable values populated as pipeline stages execute."""

    rewrite_query: str = ""
    intent: str = ""
    history: list[Any] = field(default_factory=list)
    history_loaded: bool = False
    search_result: list[Any] = field(default_factory=list)
    rerank_result: list[Any] = field(default_factory=list)
    merge_result: list[Any] = field(default_factory=list)
    entity: list[str] = field(default_factory=list)
    entity_kb_ids: list[str] = field(default_factory=list)
    graph_result: Any = None
    user_content: str = ""
    rendered_contexts: str = ""
    context_images: list[str] = field(default_factory=list)
    context_image_chunk_ids: list[str] = field(default_factory=list)
    chat_response: Any = None
    image_description: str = ""
    quoted_context: str = ""
    system_prompt_override: str = ""
    truncation: Any = None
    memory_prompt: str = ""
    used_memories: list[Any] = field(default_factory=list)
    rerank_diagnostics: Any = None
    data_analysis_failure: Any = None


@dataclass
class PipelineContext:
    """Per-execution handles; deliberately excluded from clones."""

    event_bus: Any = None
    message_id: str = ""
    user_message_id: str = ""
    cancellation_event: Event | None = None


@dataclass
class ChatManage(PipelineRequest, PipelineState, PipelineContext):
    """Full chat pipeline object, corresponding to Go's embedded ChatManage."""

    def needs_retrieval(self) -> bool:
        """Use KB retrieval for unknown intents, and web only when enabled."""
        if self.intent == "web_search":
            return self.web_search_enabled
        return self.intent in {"", "kb_search", "clarification"}

    def record_retrieval_cut(self, stage: str, candidates: int) -> None:
        """Record the first real cut, preserving the original candidate pool."""
        if self.truncation is None and candidates > 0:
            self.truncation = RetrievalTruncation(stage, candidates)

    def clone(self) -> ChatManage:
        """Copy reusable request/query context, dropping execution-only state.

        This mirrors Go's Clone: event/message handles, cancellation, history,
        results, rendered content and response are not shared with the clone.
        """
        clone = ChatManage()
        omitted_request_fields = {
            "query_image",
            "query_image_media_type",
            "faq_priority_enabled",
            "faq_direct_answer_threshold",
            "faq_score_boost",
        }
        for item in fields(PipelineRequest):
            if item.name not in omitted_request_fields:
                setattr(clone, item.name, deepcopy(getattr(self, item.name)))
        retained_state = {
            "rewrite_query",
            "intent",
            "image_description",
            "quoted_context",
            "system_prompt_override",
            "memory_prompt",
            "used_memories",
            "rendered_contexts",
            "context_images",
            "context_image_chunk_ids",
            "entity",
            "entity_kb_ids",
        }
        for item in fields(PipelineState):
            if item.name in retained_state:
                setattr(clone, item.name, deepcopy(getattr(self, item.name)))
        # Runtime handles and non-retained state use fresh defaults on clone.
        return clone


__all__ = [
    "ChatManage",
    "PipelineContext",
    "PipelineRequest",
    "PipelineState",
    "RetrievalTruncation",
]
