"""Build model-fallback prompts and messages for empty KnowledgeQA retrieval."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_prompt import (
    SOURCE_DATA_BOUNDARY_PROMPT,
    SOURCED_ANSWER_OUTPUT_PROMPT,
    append_history_messages,
    render_chat_prompt_placeholders,
)
from rag_agentic.models.api import Message

MAX_FALLBACK_KB_DOCUMENTS = 50
MAX_FALLBACK_DESCRIPTION_LENGTH = 100


class KnowledgeListingReader(Protocol):
    """Read documents visible in one already-authorized knowledge base."""

    def list_knowledge_by_knowledge_base_id(self, knowledge_base_id: str) -> Sequence[object]: ...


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
    "MAX_FALLBACK_DESCRIPTION_LENGTH",
    "MAX_FALLBACK_KB_DOCUMENTS",
    "build_fallback_kb_document_listing",
    "build_model_fallback_messages",
    "render_model_fallback_prompt",
]
