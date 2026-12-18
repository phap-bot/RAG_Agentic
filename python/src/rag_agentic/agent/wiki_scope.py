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


__all__ = ["KnowledgeTagLookup", "WikiScope", "page_passes_wiki_scope", "source_knowledge_ids"]
