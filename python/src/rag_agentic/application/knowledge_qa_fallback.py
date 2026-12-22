"""Build model-fallback prompts and messages for empty KnowledgeQA retrieval."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
import logging
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.chat_completion_stream import ChatCompletionStreamEvent
from rag_agentic.application.chat_completion import (
    ChatCompletionConfig,
    ModelGovernanceAttemptRepository,
)
from rag_agentic.application.chat_completion_stream import (
    StreamingChatModelService,
    start_knowledge_chat_stream,
)
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_prompt import (
    SOURCE_DATA_BOUNDARY_PROMPT,
    SOURCED_ANSWER_OUTPUT_PROMPT,
    append_history_messages,
    render_chat_prompt_placeholders,
)
from rag_agentic.models.api import Message
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.application.knowledge_qa_finalization import publish_fallback_answer

MAX_FALLBACK_KB_DOCUMENTS = 50
MAX_FALLBACK_DESCRIPTION_LENGTH = 100
logger = logging.getLogger(__name__)


class KnowledgeListingReader(Protocol):
    """Read documents visible in one already-authorized knowledge base."""

    def list_knowledge_by_knowledge_base_id(self, knowledge_base_id: str) -> Sequence[object]: ...


class KnowledgeQAFallbackHandler:
    """Run model or fixed fallback after retrieval reports no results.

    The host supplies the model stream starter and event encoder so fallback
    uses the same tenant authorization, governance, and transport policies as
    ordinary QA. This callable can be passed directly as ``on_search_nothing``.
    """

    def __init__(
        self,
        list_knowledge: Callable[[str], Sequence[object]],
        emit_event: Callable[[Any, ChatCompletionStreamEvent], None],
        *,
        start_model_stream: Callable[
            [ChatManage, Sequence[Message]], Iterable[ChatCompletionStreamEvent] | None
        ]
        | None = None,
        finalize_turn: Callable[[ChatManage, ChatCompletionStreamEvent], None] | None = None,
        executor: Executor | None = None,
    ) -> None:
        self._list_knowledge = list_knowledge
        self._emit_event = emit_event
        self._start_model_stream = start_model_stream
        self._finalize_turn = finalize_turn
        self._executor = executor or ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="knowledge-qa-fallback"
        )
        self._owns_executor = executor is None

    def __call__(self, _context: Any, chat: ChatManage) -> None:
        strategy = getattr(chat.fallback_strategy, "value", chat.fallback_strategy)
        if (
            str(strategy).lower() != "model"
            or not chat.fallback_prompt.strip()
            or chat.event_bus is None
            or self._start_model_stream is None
        ):
            self._publish_fixed(chat)
            return
        try:
            prompt = render_model_fallback_prompt(chat, self._list_knowledge)
            messages = build_model_fallback_messages(chat, prompt)
        except Exception:
            logger.exception("knowledge QA fallback prompt preparation failed")
            self._publish_fixed(chat)
            return
        execution_context = copy_context()
        self._executor.submit(execution_context.run, self._consume_model_stream, chat, messages)

    def _consume_model_stream(self, chat: ChatManage, messages: Sequence[Message]) -> None:
        try:
            stream = self._start_model_stream(chat, messages)
        except Exception:
            logger.exception("knowledge QA fallback model stream could not start")
            self._publish_fixed(chat)
            return
        if stream is None:
            self._publish_fixed(chat)
            return

        answer_parts: list[str] = []
        try:
            for event in stream:
                if chat.cancellation_event is not None and chat.cancellation_event.is_set():
                    return
                if event.type != "final_answer":
                    # Go's fallback stream forwards answer chunks and ignores
                    # provider thought/error frames before its fixed fallback.
                    continue
                if not event.done:
                    answer_parts.append(event.content)
                    self._emit_event(
                        chat.event_bus,
                        replace(event, data={**event.data, "is_fallback": True}),
                    )
                    continue

                answer_parts.append(event.content)
                terminal = replace(
                    event,
                    content="".join(answer_parts),
                    data={**event.data, "is_fallback": True},
                )
                chat.chat_response = {"content": terminal.content}
                if self._finalize_turn is not None:
                    try:
                        self._finalize_turn(chat, terminal)
                    except Exception:
                        logger.exception("knowledge QA fallback answer persistence failed")
                        self._emit_terminal_error(chat, "Failed to save assistant message")
                        return
                self._emit_event(chat.event_bus, replace(event, data=terminal.data))
                return
        except Exception:
            logger.exception("knowledge QA fallback model stream failed")
            if chat.cancellation_event is not None and chat.cancellation_event.is_set():
                return
            self._publish_fixed(chat)
            return

        if chat.cancellation_event is None or not chat.cancellation_event.is_set():
            logger.warning("knowledge QA fallback model stream ended without a terminal answer")
            self._publish_fixed(chat)

    def _publish_fixed(self, chat: ChatManage) -> None:
        try:
            publish_fallback_answer(
                chat,
                chat.fallback_response,
                self._emit_event,
                finalize_turn=self._finalize_turn,
            )
        except Exception:
            logger.exception("knowledge QA fixed fallback persistence failed")
            self._emit_terminal_error(chat, "Failed to save assistant message")

    def _emit_terminal_error(self, chat: ChatManage, content: str) -> None:
        if chat.event_bus is not None:
            self._emit_event(
                chat.event_bus,
                ChatCompletionStreamEvent(
                    id=f"fallback-error-{uuid4()}",
                    type="error",
                    session_id=chat.session_id,
                    content=content,
                    done=True,
                ),
            )

    def close(self, wait: bool = True) -> None:
        """Stop only the worker pool created by this handler."""
        if self._owns_executor:
            self._executor.shutdown(wait=wait)


def make_model_fallback_stream_starter(
    model_service: StreamingChatModelService,
    *,
    governance_repository: ModelGovernanceAttemptRepository | None = None,
    shared_model: bool = False,
    fixed_model: bool = False,
) -> Callable[[ChatManage, Sequence[Message]], Iterable[ChatCompletionStreamEvent]]:
    """Bind fallback to Python's normal governed and context-aware LLM stream."""

    def start(chat: ChatManage, messages: Sequence[Message]) -> Iterable[ChatCompletionStreamEvent]:
        config_values = chat.summary_config if isinstance(chat.summary_config, Mapping) else {}
        try:
            temperature = float(config_values.get("temperature", 0) or 0)
        except (TypeError, ValueError):
            temperature = 0.0
        try:
            max_completion_tokens = int(config_values.get("max_completion_tokens", 0) or 0)
        except (TypeError, ValueError):
            max_completion_tokens = 0
        registry = ModelContextRegistry(citations_enabled=chat.citations_enabled())
        tenant_id = chat.chat_model_tenant_id or chat.tenant_id
        return start_knowledge_chat_stream(
            model_service,
            tenant_id,
            chat.chat_model_id,
            chat.session_id,
            ChatCompletionConfig(
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
                thinking=False,
            ),
            messages,
            model_context=registry,
            cancellation_event=chat.cancellation_event,
            governance_repository=governance_repository,
            shared_model=shared_model,
            fixed_model=fixed_model,
        )

    return start


def render_model_fallback_prompt(
    chat: ChatManage,
    list_knowledge: Callable[[str], Sequence[object]],
) -> str:
    """Render Go's fallback template with the current query and KB listing."""
    query = chat.rewrite_query.strip() or chat.query
    rendered = render_chat_prompt_placeholders(
        chat.fallback_prompt,
        {
            "query": query,
            "language": chat.language,
            "kb_documents": build_fallback_kb_document_listing(chat, list_knowledge),
        },
    )
    if chat.image_description and not chat.chat_model_supports_vision:
        rendered += "\n\n[用户上传图片内容]\n" + chat.image_description
    if chat.quoted_context:
        rendered += "\n\n" + chat.quoted_context
    return rendered


def build_fallback_kb_document_listing(
    chat: ChatManage,
    list_knowledge: Callable[[str], Sequence[object]],
) -> str:
    """List up to 50 enabled document titles from the request's KB scopes."""
    knowledge_base_ids: list[str] = []
    seen: set[str] = set()
    for target in chat.search_targets:
        knowledge_base_id = _read(target, "knowledge_base_id", "")
        if knowledge_base_id and knowledge_base_id not in seen:
            seen.add(knowledge_base_id)
            knowledge_base_ids.append(knowledge_base_id)
    for knowledge_base_id in chat.knowledge_base_ids:
        if knowledge_base_id and knowledge_base_id not in seen:
            seen.add(knowledge_base_id)
            knowledge_base_ids.append(knowledge_base_id)

    lines: list[str] = []
    total = 0
    for knowledge_base_id in knowledge_base_ids:
        if total >= MAX_FALLBACK_KB_DOCUMENTS:
            break
        try:
            documents = list_knowledge(knowledge_base_id)
        except Exception:
            # Go logs and continues when a single KB listing fails.
            continue
        for document in documents:
            if total >= MAX_FALLBACK_KB_DOCUMENTS:
                break
            if _read(document, "enable_status", "enabled") != "enabled":
                continue
            title = str(_read(document, "title", "") or _read(document, "filename", "") or "")
            if not title:
                continue
            file_type = str(_read(document, "file_type", "") or "")
            description = str(_read(document, "description", "") or "")
            line = f"- {title}"
            if file_type:
                line += f" ({file_type})"
            if description:
                if len(description) > MAX_FALLBACK_DESCRIPTION_LENGTH:
                    description = description[:MAX_FALLBACK_DESCRIPTION_LENGTH] + "..."
                line += f": {description}"
            lines.append(line)
            total += 1

    if not lines:
        return ""
    if total >= MAX_FALLBACK_KB_DOCUMENTS:
        lines.append(f"... (showing first {MAX_FALLBACK_KB_DOCUMENTS} documents)")
    return "\n".join(lines) + "\n"


def build_model_fallback_messages(chat: ChatManage, prompt_content: str) -> list[Message]:
    """Build the fallback system/history/user messages used by Go's stream."""
    messages: list[Message] = []
    if prompt_content.strip():
        messages.append(
            Message(
                role="system",
                content=(
                    prompt_content
                    + "\n\n"
                    + SOURCE_DATA_BOUNDARY_PROMPT
                    + "\n\n"
                    + SOURCED_ANSWER_OUTPUT_PROMPT
                ),
            )
        )
    messages = append_history_messages(messages, chat.history)
    user_message = Message(role="user", content=chat.rewrite_query.strip() or chat.query)
    if chat.chat_model_supports_vision and chat.images:
        user_message.images = list(chat.images)
    messages.append(user_message)
    return messages


def _read(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


__all__ = [
    "KnowledgeListingReader",
    "KnowledgeQAFallbackHandler",
    "MAX_FALLBACK_DESCRIPTION_LENGTH",
    "MAX_FALLBACK_KB_DOCUMENTS",
    "build_fallback_kb_document_listing",
    "build_model_fallback_messages",
    "make_model_fallback_stream_starter",
    "render_model_fallback_prompt",
]
