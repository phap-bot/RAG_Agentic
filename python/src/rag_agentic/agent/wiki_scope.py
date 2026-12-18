"""Server-owned document and tag scope checks for wiki pages.

Ported from Tencent/WeKnora's ``internal/agent/tools/wiki_tools.go`` and
``scope_authorization.go``; see the repository LICENSE.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


KnowledgeTagLookup = Callable[
    [Sequence[str]], Mapping[str, Sequence[str | Mapping[str, Any] | Any]]
]


@dataclass(frozen=True, slots=True)
class WikiScope:
    """Effective server-side source scope for one wiki knowledge base."""

    knowledge_base_id: str
    knowledge_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class WikiSearchTarget:
    """Authorized search target fields needed to derive a wiki scope.

    This is the narrow Python boundary corresponding to Go's SearchTarget;
    callers should populate it only from request authorization results.
    """

    type: str
    knowledge_base_id: str
    tenant_id: int = 0
    knowledge_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()
    scope_tag_ids: tuple[str, ...] = ()


def build_wiki_scopes_from_search_targets(
    search_targets: Sequence[WikiSearchTarget],
    wiki_knowledge_base_ids: Sequence[str],
) -> tuple[WikiScope, ...]:
    """Merge authorized target alternatives for knowledge bases with Wiki enabled.

    A target's resolved document IDs take precedence over its tag fields because
    those IDs already represent the document/tag intersection. Alternatives
    across targets are unioned. A whole-KB target supersedes narrower targets.
    """
    wiki_ids = _deduplicate_nonempty(wiki_knowledge_base_ids)
    allowed = set(wiki_ids)
    documents_by_kb: dict[str, list[str]] = {}
    tags_by_kb: dict[str, list[str]] = {}
    unrestricted: set[str] = set()

    for target in search_targets:
        if target is None or target.knowledge_base_id not in allowed:
            continue
        kb_id = target.knowledge_base_id
        knowledge_ids = _deduplicate_nonempty(target.knowledge_ids)
        tag_ids = _deduplicate_nonempty((*target.tag_ids, *target.scope_tag_ids))
        if knowledge_ids:
            _extend_unique(documents_by_kb.setdefault(kb_id, []), knowledge_ids)
        elif tag_ids:
            _extend_unique(tags_by_kb.setdefault(kb_id, []), tag_ids)
        elif target.type == "knowledge_base":
            unrestricted.add(kb_id)
        # An empty "knowledge" target is malformed and grants no access.

    scopes: list[WikiScope] = []
    for kb_id in wiki_ids:
        if kb_id in unrestricted:
            scopes.append(WikiScope(kb_id))
        elif kb_id in documents_by_kb or kb_id in tags_by_kb:
            scopes.append(WikiScope(
                kb_id,
                tuple(documents_by_kb.get(kb_id, ())),
                tuple(tags_by_kb.get(kb_id, ())),
            ))
    return tuple(scopes)


def _deduplicate_nonempty(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _extend_unique(destination: list[str], values: Sequence[str]) -> None:
    present = set(destination)
    for value in values:
        if value and value not in present:
            destination.append(value)
            present.add(value)


def source_knowledge_ids(page: Mapping[str, Any]) -> tuple[str, ...]:
    """Parse IDs from stored ``source_refs`` entries (``id`` or ``id|title``)."""
    refs = page.get("source_refs") or ()
    if not isinstance(refs, Sequence) or isinstance(refs, (str, bytes, bytearray)):
        return ()
    ids: list[str] = []
    for ref in refs:
        if not isinstance(ref, str):
            continue
        knowledge_id = ref.strip().split("|", 1)[0].strip()
        if knowledge_id:
            ids.append(knowledge_id)
    return tuple(ids)


def page_passes_wiki_scope(
    page: Mapping[str, Any],
    scope: WikiScope,
    get_knowledge_tags: KnowledgeTagLookup | None = None,
) -> bool:
    """Apply document/tag restrictions and fail closed on missing provenance.

    Tag lookup errors are allowed to propagate so callers cannot accidentally
    turn a backend failure into broader wiki access.
    """
    allowed_knowledge = {value for value in scope.knowledge_ids if value}
    allowed_tags = {value for value in scope.tag_ids if value}
    if not allowed_knowledge and not allowed_tags:
        return True

    if page.get("page_type") == "index":
        return False
    source_ids = tuple(dict.fromkeys(source_knowledge_ids(page)))
    if not source_ids:
        return False
    if allowed_knowledge.intersection(source_ids):
        return True
    if not allowed_tags or get_knowledge_tags is None:
        return False

    tags_by_knowledge = get_knowledge_tags(source_ids)
    for knowledge_id in source_ids:
        for tag in tags_by_knowledge.get(knowledge_id, ()):
            tag_id = _tag_id(tag)
            if tag_id and tag_id in allowed_tags:
                return True
    return False


def _tag_id(tag: str | Mapping[str, Any] | Any) -> str:
    if isinstance(tag, str):
        return tag
    if isinstance(tag, Mapping):
        value = tag.get("id", "")
    else:
        value = getattr(tag, "id", "")
    return value if isinstance(value, str) else ""


__all__ = [
    "KnowledgeTagLookup",
    "WikiScope",
    "WikiSearchTarget",
    "build_wiki_scopes_from_search_targets",
    "page_passes_wiki_scope",
    "source_knowledge_ids",
]
