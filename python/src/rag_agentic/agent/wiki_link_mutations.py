"""Transactional helpers for machine maintained links between Wiki pages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


class WikiLinkMutationService(Protocol):
    def get_page_by_slug(self, knowledge_base_id: str, slug: str) -> Mapping[str, Any] | None: ...
    def update_auto_linked_content(self, page: Mapping[str, Any]) -> Any: ...


WikiContentRewrite = Callable[[str], str]


@dataclass(frozen=True, slots=True)
class AppliedWikiContentChange:
    page: Mapping[str, Any]
    original_content: str


def apply_incoming_wiki_content_rewrite(
    service: WikiLinkMutationService,
    knowledge_base_id: str,
    incoming_slugs: Sequence[str],
    rewrite: WikiContentRewrite,
) -> tuple[list[AppliedWikiContentChange], list[str], str | None]:
    """Rewrite incoming pages in order and return prior writes for rollback."""
    changes: list[AppliedWikiContentChange] = []
    updated_slugs: list[str] = []
    for source_slug in dict.fromkeys(slug for slug in incoming_slugs if slug):
        try:
            page = service.get_page_by_slug(knowledge_base_id, source_slug)
            if page is None:
                raise RuntimeError("empty result")
        except Exception as exc:
            return changes, updated_slugs, f"load incoming page {source_slug}: {exc}"
        if not isinstance(page, Mapping):
            return changes, updated_slugs, f"load incoming page {source_slug}: invalid page record"
        original_content = page.get("content")
        if not isinstance(original_content, str):
            original_content = ""
        updated_content = rewrite(original_content)
        if updated_content == original_content:
            continue
        updated_page = dict(page)
        updated_page["content"] = updated_content
        try:
            service.update_auto_linked_content(updated_page)
        except Exception as exc:
            return changes, updated_slugs, f"update incoming page {source_slug}: {exc}"
        changes.append(AppliedWikiContentChange(updated_page, original_content))
        updated_slugs.append(source_slug)
    return changes, updated_slugs, None


def rollback_wiki_content_changes(
    service: WikiLinkMutationService,
    changes: Sequence[AppliedWikiContentChange],
) -> str | None:
    """Restore rewritten pages in reverse order and report all failures."""
    failures: list[str] = []
    for change in reversed(changes):
        page = dict(change.page)
        page["content"] = change.original_content
        try:
            service.update_auto_linked_content(page)
        except Exception as exc:
            failures.append(f"{page.get('slug', '')}: {exc}")
    return f"failed to roll back incoming pages: {'; '.join(failures)}" if failures else None


def join_wiki_mutation_errors(primary: str, *extras: str | None) -> str:
    return "; ".join((primary, *(extra for extra in extras if extra)))


__all__ = [
    "AppliedWikiContentChange",
    "WikiContentRewrite",
    "WikiLinkMutationService",
    "apply_incoming_wiki_content_rewrite",
    "join_wiki_mutation_errors",
    "rollback_wiki_content_changes",
]
