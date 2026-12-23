"""Build the knowledge-base directory injected into an agent system prompt."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
import logging
from typing import Any, Protocol

from rag_agentic.agent.system_prompt import KnowledgeBasePromptInfo, RecentDocumentInfo
from rag_agentic.application.agent_knowledge_scope import KnowledgeBaseCapabilities
from rag_agentic.application.agent_knowledge_snapshot import AgentKnowledgeBaseSnapshot
from rag_agentic.models.agent import SelectedDocumentInfo


logger = logging.getLogger(__name__)
_PAGE_SIZE = 10


@dataclass(frozen=True, slots=True)
class KnowledgeListingPage:
    total: int
    items: Sequence[Mapping[str, Any]]


class AgentPromptKnowledgeRepository(Protocol):
    """Tenant-scoped document metadata needed for a prompt directory."""

    def list_faq_entries(
        self, tenant_id: int, knowledge_base_id: str, *, page: int, page_size: int
    ) -> KnowledgeListingPage | None: ...

    def list_completed_knowledge(
        self, tenant_id: int, knowledge_base_id: str, *, page: int, page_size: int
    ) -> KnowledgeListingPage | None: ...


class SelectedDocumentRepository(Protocol):
    """Caller-bound shared access for explicit document mentions."""

    def get_knowledge_batch_with_shared_access(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...


class SelectedDocumentMetadataError(RuntimeError):
    """The shared-access document metadata batch could not be loaded."""


def build_agent_knowledge_base_prompt_info(
    knowledge_base_ids: Sequence[str],
    knowledge_base_tenants: Mapping[str, int],
    *,
    caller_tenant_id: int,
    snapshot: AgentKnowledgeBaseSnapshot,
    knowledge: AgentPromptKnowledgeRepository,
) -> tuple[KnowledgeBasePromptInfo, ...]:
    """Build prompt-visible KB metadata with Go-compatible FAQ fallback.

    KB IDs and tenant owners must already be resolved by the caller's search
    authorization flow. Listing errors remain soft: the KB still appears with
    the metadata available, and only a failed KB lookup gets an ID placeholder.
    """
    prompt_infos: list[KnowledgeBasePromptInfo] = []
    for knowledge_base_id in knowledge_base_ids:
        tenant_id = knowledge_base_tenants.get(knowledge_base_id, 0) or caller_tenant_id
        try:
            knowledge_base = snapshot.resolve(
                knowledge_base_id,
                tenant_scoped=True,
                tenant_id=tenant_id,
            )
        except Exception:
            logger.warning(
                "failed to resolve agent prompt knowledge base %s",
                knowledge_base_id,
                exc_info=True,
            )
            prompt_infos.append(KnowledgeBasePromptInfo(id=knowledge_base_id))
            continue
        if not isinstance(knowledge_base, Mapping):
            prompt_infos.append(KnowledgeBasePromptInfo(id=knowledge_base_id))
            continue
        if knowledge_base.get("is_temporary") is True:
            continue

        kb_type = str(knowledge_base.get("type") or "")
        doc_count = 0
        recent_documents: list[RecentDocumentInfo] = []

        if kb_type == "faq":
            try:
                page = knowledge.list_faq_entries(
                    tenant_id, knowledge_base_id, page=1, page_size=_PAGE_SIZE
                )
            except Exception:
                logger.warning(
                    "failed to list FAQ entries for agent prompt KB %s",
                    knowledge_base_id,
                    exc_info=True,
                )
            else:
                if page is not None:
                    doc_count = page.total
                    recent_documents.extend(_faq_prompt_document(item) for item in page.items[:_PAGE_SIZE])

        if kb_type != "faq" or not recent_documents:
            try:
                page = knowledge.list_completed_knowledge(
                    tenant_id, knowledge_base_id, page=1, page_size=_PAGE_SIZE
                )
            except Exception:
                page = None
            if page is not None:
                doc_count = page.total
                recent_documents.extend(
                    _knowledge_prompt_document(item) for item in page.items[:_PAGE_SIZE]
                )

        if not kb_type:
            kb_type = "document"
        capabilities = KnowledgeBaseCapabilities.from_knowledge_base(knowledge_base)
        retrieval_capabilities = tuple(
            name
            for name, enabled in (
                ("wiki", capabilities.wiki),
                ("chunks", capabilities.vector or capabilities.keyword),
            )
            if enabled
        )
        profile = knowledge_base.get("generated_profile")
        prompt_infos.append(
            KnowledgeBasePromptInfo(
                id=str(knowledge_base.get("id") or knowledge_base_id),
                name=str(knowledge_base.get("name") or ""),
                type=kb_type,
                description=str(knowledge_base.get("description") or ""),
                doc_count=doc_count,
                capabilities=retrieval_capabilities,
                recent_docs=tuple(recent_documents[:_PAGE_SIZE]),
                profile=profile if _profile_has_text(profile) else None,
            )
        )
    return tuple(prompt_infos)


def resolve_selected_document_prompt_info(
    knowledge_ids: Sequence[str],
    *,
    caller_tenant_id: int,
    knowledge: SelectedDocumentRepository,
) -> tuple[SelectedDocumentInfo, ...]:
    """Resolve selected document metadata through the caller's shared access."""
    if not knowledge_ids:
        return ()
    try:
        rows = knowledge.get_knowledge_batch_with_shared_access(caller_tenant_id, knowledge_ids)
    except Exception as exc:
        raise SelectedDocumentMetadataError("failed to get selected document metadata") from exc

    by_id = {
        str(row.get("id") or ""): row
        for row in rows
        if isinstance(row, Mapping) and row.get("id")
    }
    selected: list[SelectedDocumentInfo] = []
    for knowledge_id in knowledge_ids:
        row = by_id.get(knowledge_id)
        if row is None:
            logger.warning("selected knowledge %s was not found", knowledge_id)
            continue
        selected.append(
            SelectedDocumentInfo(
                knowledge_id=knowledge_id,
                knowledge_base_id=str(row.get("knowledge_base_id") or ""),
                title=str(row.get("title") or ""),
                file_name=str(row.get("file_name") or ""),
                file_type=str(row.get("file_type") or ""),
            )
        )
    return tuple(selected)


def _faq_prompt_document(entry: Mapping[str, Any]) -> RecentDocumentInfo:
    question = str(entry.get("standard_question") or "")
    return RecentDocumentInfo(
        chunk_id=str(entry.get("chunk_id") or ""),
        knowledge_id=str(entry.get("knowledge_id") or ""),
        knowledge_base_id=str(entry.get("knowledge_base_id") or ""),
        title=question,
        type="faq",
        created_at=_date_only(entry.get("created_at")),
        faq_standard_question=question,
        faq_similar_questions=tuple(entry.get("similar_questions") or ()),
        faq_answers=tuple(entry.get("answers") or ()),
    )


def _knowledge_prompt_document(knowledge: Mapping[str, Any]) -> RecentDocumentInfo:
    return RecentDocumentInfo(
        knowledge_id=str(knowledge.get("id") or ""),
        title=str(knowledge.get("title") or ""),
        description=str(knowledge.get("description") or ""),
        file_name=str(knowledge.get("file_name") or ""),
        file_size=int(knowledge.get("file_size") or 0),
        type=str(knowledge.get("file_type") or ""),
        created_at=_date_only(knowledge.get("created_at")),
    )


def _date_only(value: Any) -> str:
    if isinstance(value, (datetime, date)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, str):
        return value[:10]
    return ""


def _profile_has_text(profile: Any) -> bool:
    if profile is None:
        return False
    if isinstance(profile, Mapping):
        gist = profile.get("gist")
        topics = profile.get("topics")
        questions = profile.get("typical_questions")
    else:
        gist = getattr(profile, "gist", "")
        topics = getattr(profile, "topics", ())
        questions = getattr(profile, "typical_questions", ())
    gist = str(gist or "").strip()
    return bool(gist or topics or questions)


__all__ = [
    "AgentPromptKnowledgeRepository",
    "KnowledgeListingPage",
    "SelectedDocumentRepository",
    "SelectedDocumentMetadataError",
    "build_agent_knowledge_base_prompt_info",
    "resolve_selected_document_prompt_info",
]
