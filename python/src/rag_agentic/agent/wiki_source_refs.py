"""Resolve model supplied Wiki source refs against server owned records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from rag_agentic.agent.wiki_scope import (
    KnowledgeTagLookup,
    WikiSearchTarget,
    build_wiki_scopes_from_search_targets,
    page_passes_wiki_scope,
)


class WikiKnowledgeLookup(Protocol):
    def get_knowledge_by_id_only(self, knowledge_id: str) -> Mapping[str, Any] | None: ...


@dataclass(frozen=True, slots=True)
class WikiSourceDocument:
    knowledge_id: str
    title: str
    knowledge_base_id: str


def resolve_wiki_source_documents(
    refs: Sequence[str],
    knowledge_service: WikiKnowledgeLookup | None,
    search_targets: Sequence[WikiSearchTarget],
    get_knowledge_tags: KnowledgeTagLookup | None = None,
) -> tuple[WikiSourceDocument, ...]:
    """Resolve and authorize refs, ignoring model titles and deduplicating IDs.

    Source refs supplied by an LLM are untrusted. The stored title and owner
    KB always come from the knowledge service, and each source must match the
    current Agent turn's resolved SearchTarget scope.
    """
    if not refs:
        return ()
    if knowledge_service is None:
        raise RuntimeError("knowledge service is unavailable")

    target_kbs = tuple(dict.fromkeys(
        target.knowledge_base_id
        for target in search_targets
        if target is not None and target.knowledge_base_id
    ))
    scopes = build_wiki_scopes_from_search_targets(search_targets, target_kbs)
    scopes_by_kb = {scope.knowledge_base_id: scope for scope in scopes}
    documents: list[WikiSourceDocument] = []
    seen: set[str] = set()
    for ref in refs:
        knowledge_id = _source_id(ref)
        if not knowledge_id or knowledge_id in seen:
            continue
        seen.add(knowledge_id)
        try:
            record = knowledge_service.get_knowledge_by_id_only(knowledge_id)
        except Exception as exc:
            raise RuntimeError(f"document {knowledge_id} not found: {exc}") from exc
        if not isinstance(record, Mapping) or not _nonempty_string(record.get("id")):
            raise RuntimeError(f"document {knowledge_id} not found: empty result")
        actual_id = record["id"]
        if actual_id != knowledge_id:
            raise RuntimeError(f"document lookup for {knowledge_id} returned mismatched id {actual_id}")
        kb_id = record.get("knowledge_base_id")
        scope = scopes_by_kb.get(kb_id) if isinstance(kb_id, str) else None
        if scope is None:
            raise RuntimeError(f"knowledge base {kb_id or ''} is not within the current Agent scope")
        try:
            allowed = page_passes_wiki_scope(
                {"page_type": "concept", "source_refs": [actual_id]},
                scope,
                get_knowledge_tags,
            )
        except Exception as exc:
            raise RuntimeError(f"failed to validate document scope: {exc}") from exc
        if not allowed:
            raise RuntimeError(f"document {actual_id} is not within the current @mention scope")
        title = record.get("title")
        if not isinstance(title, str) or not title.strip():
            title = record.get("file_name")
        documents.append(WikiSourceDocument(
            knowledge_id=actual_id,
            title=title.strip() if isinstance(title, str) else "",
            knowledge_base_id=kb_id,
        ))
    return tuple(documents)


def wiki_source_refs(documents: Sequence[WikiSourceDocument]) -> list[str]:
    return [format_wiki_source_ref(item.knowledge_id, item.title) for item in documents]


def wiki_source_knowledge_ids(documents: Sequence[WikiSourceDocument]) -> list[str]:
    return [item.knowledge_id for item in documents]


def wiki_source_knowledge_base_hints(
    documents: Sequence[WikiSourceDocument], allowed_knowledge_base_ids: Sequence[str]
) -> tuple[str, ...]:
    allowed = set(allowed_knowledge_base_ids)
    hints: list[str] = []
    for document in documents:
        kb_id = document.knowledge_base_id
        if kb_id and kb_id not in allowed:
            raise ValueError(
                f"source document {document.knowledge_id} belongs to knowledge base {kb_id}, "
                "which is outside the Wiki scope"
            )
        if kb_id:
            hints.append(kb_id)
    return tuple(dict.fromkeys(hints))


def format_wiki_source_ref(knowledge_id: str, title: str = "") -> str:
    knowledge_id, title = knowledge_id.strip(), title.strip()
    return f"{knowledge_id}|{title}" if title else knowledge_id


def _source_id(ref: str) -> str:
    return ref.strip().split("|", 1)[0].strip()


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


__all__ = [
    "WikiKnowledgeLookup",
    "WikiSourceDocument",
    "format_wiki_source_ref",
    "resolve_wiki_source_documents",
    "wiki_source_knowledge_base_hints",
    "wiki_source_knowledge_ids",
    "wiki_source_refs",
]
