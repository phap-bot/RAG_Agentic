"""Turn merged retrieval hits into the user message consumed by chat LLMs."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
import logging
import re
from typing import Any, Callable

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import INTO_CHAT_MESSAGE, EventType, NextPlugin, PluginError
from rag_agentic.application.chat_prompt import render_chat_prompt_placeholders
from rag_agentic.application.chat_references import ChatReference, enriched_chat_passage

logger = logging.getLogger(__name__)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FAQ_CHUNK = "faq"


@dataclass(frozen=True, slots=True)
class IntoChatMessageError:
    description: str


class IntoChatMessagePlugin:
    """Render document context, FAQ priority and user content for chat."""

    def __init__(
        self,
        event_manager: Any | None = None,
        *,
        persist_rendered_content: Callable[[str, str, str], None] | None = None,
        read_context_image: Callable[[ChatReference], str | None] | None = None,
    ) -> None:
        self._persist = persist_rendered_content
        self._read_context_image = read_context_image
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [INTO_CHAT_MESSAGE]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        query = chat_manage.query.strip()
        if _CONTROL.search(chat_manage.query) or re.search(
            r"(?is)<\s*(script|iframe|object)\b", query
        ):
            return PluginError("Failed to generate search content", "template_execution_failed", ValueError("user query contains invalid content"))

        if not chat_manage.needs_retrieval():
            rewritten = chat_manage.rewrite_query.strip()
            if rewritten and not _CONTROL.search(rewritten):
                query = rewritten
            user_content = _append_user_extras(chat_manage, query)
            chat_manage.rendered_contexts = ""
            chat_manage.user_content = _render_template(
                _context_template(chat_manage), user_content, "", chat_manage.language
            )
            return next_plugin()

        results = list(chat_manage.merge_result)
        faqs = [result for result in results if result.chunk_type == _FAQ_CHUNK]
        docs = [result for result in results if result.chunk_type != _FAQ_CHUNK]
        faq_priority = chat_manage.faq_priority_enabled and bool(faqs)
        ordered = [*faqs, *docs] if faq_priority else results
        exact_index = _exact_faq_index(faqs, chat_manage.faq_direct_answer_threshold) if faq_priority else -1

        sections = [_document_header(ordered)]
        passages: list[str] = []
        if faq_priority:
            passages.append('<source type="faq" priority="high">')
            for index, result in enumerate(faqs, 1):
                exact = ' match="exact"' if index - 1 == exact_index else ""
                passages.append(f'<context id="FAQ-{index}"{exact}>{_passage(result)}</context>')
            passages.append("</source>")
            if docs:
                passages.append('<source type="document" priority="supplementary">')
                passages.extend(
                    f'<context id="DOC-{index}">{_passage(result)}</context>'
                    for index, result in enumerate(docs, 1)
                )
                passages.append("</source>")
        else:
            passages.extend(
                f'<context id="{index}">{_passage(result)}</context>'
                for index, result in enumerate(results, 1)
            )
        chat_manage.rendered_contexts = "\n".join(part for part in [*sections, *passages] if part)
        content = _render_template(
            _context_template(chat_manage), query, chat_manage.rendered_contexts, chat_manage.language
        )
        if chat_manage.image_description and not chat_manage.chat_model_supports_vision:
            content += "\n\n[用户上传图片内容]\n" + chat_manage.image_description
        if chat_manage.quoted_context:
            content += "\n\n" + chat_manage.quoted_context
        content = _append_attachments(chat_manage, content)
        chat_manage.user_content = content
        self._attach_context_images(chat_manage, ordered)
        if (
            self._persist
            and chat_manage.user_message_id
            and content
            and content != chat_manage.query
        ):
            self._persist(chat_manage.session_id, chat_manage.user_message_id, content)
        return next_plugin()

    def _attach_context_images(self, chat_manage: ChatManage, ordered: list[Any]) -> None:
        chat_manage.context_images = []
        chat_manage.context_image_chunk_ids = []
        if not chat_manage.chat_model_supports_vision or self._read_context_image is None:
            return
        for result in ordered:
            if len(chat_manage.context_images) >= 10:
                break
            if not result.matched_images:
                continue
            reference = ChatReference.from_search_hit(result)
            try:
                image = self._read_context_image(reference)
            except Exception:
                logger.warning("retrieved context image unavailable chunk_id=%s", result.id, exc_info=True)
                continue
            if image:
                chat_manage.context_images.append(image)
                chat_manage.context_image_chunk_ids.append(result.id)


def _exact_faq_index(faqs: list[Any], threshold: float) -> int:
    for index, result in enumerate(faqs):
        metadata = result.metadata or {}
        raw = metadata.get("base_score", result.score)
        try:
            score = float(raw)
        except (TypeError, ValueError):
            score = result.score
        if score >= threshold:
            return index
    return -1


def _document_header(results: list[Any]) -> str:
    seen: set[str] = set()
    rows = ["<documents>"]
    for result in results:
        if not result.knowledge_id or result.knowledge_id in seen:
            continue
        seen.add(result.knowledge_id)
        title = result.knowledge_title or result.knowledge_filename
        if not title:
            continue
        rows.extend(["<document>", f"<title>{escape(title)}</title>"])
        if result.knowledge_description:
            rows.append(f"<description>{escape(result.knowledge_description)}</description>")
        if result.knowledge_custom_metadata:
            rows.append(f"<metadata>{escape(result.knowledge_custom_metadata)}</metadata>")
        rows.append("</document>")
    return "\n".join([*rows, "</documents>"]) if len(rows) > 1 else ""


def _passage(result: Any) -> str:
    return enriched_chat_passage(ChatReference.from_search_hit(result))


def _context_template(chat_manage: ChatManage) -> str:
    config = chat_manage.summary_config
    if isinstance(config, dict):
        return str(config.get("context_template") or "")
    return str(getattr(config, "context_template", "") or "")


def _render_template(template: str, query: str, contexts: str, language: str) -> str:
    return render_chat_prompt_placeholders(
        template or "{{query}}\n\n{{contexts}}",
        {"query": query, "contexts": contexts, "language": language},
    )


def _append_user_extras(chat_manage: ChatManage, content: str) -> str:
    if chat_manage.image_description and not chat_manage.chat_model_supports_vision:
        content += "\n\n[用户上传图片内容]\n" + chat_manage.image_description
    if chat_manage.quoted_context:
        content += "\n\n" + chat_manage.quoted_context
    return _append_attachments(chat_manage, content)


def _append_attachments(chat_manage: ChatManage, content: str) -> str:
    if not chat_manage.attachments:
        return content
    from rag_agentic.application.query_understanding import build_conversation_attachment_prompt

    return content + build_conversation_attachment_prompt(chat_manage.attachments)


__all__ = ["IntoChatMessagePlugin"]
