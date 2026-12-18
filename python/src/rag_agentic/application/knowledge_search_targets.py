"""Resolve QA mentions into authorized, engine-ready search targets.

Ports ``sessionService.buildSearchTargets``. The caller supplies storage and
authorization boundaries; this module owns target precedence, tag resolution,
and explicit-scope recall behavior.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.knowledge_scope_resolution import TagKnowledgeScope


class KnowledgeSearchTargetAccess(Protocol):
    """Storage and caller-bound authorization for target construction."""

    def get_knowledge_bases_by_ids_only(
        self, knowledge_base_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...

    def can_read_knowledge_base(
        self, knowledge_base_id: str, owner_tenant_id: int
    ) -> bool: ...

    def get_knowledge_batch_with_shared_access(
        self, tenant_id: int, knowledge_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...

    def list_knowledge_ids_by_tag_ids(
        self, tenant_id: int, knowledge_base_id: str, tag_ids: Sequence[str]
    ) -> Sequence[str]: ...


class KnowledgeSearchTargetBuildError(RuntimeError):
    """A tag scope could not be resolved into retrievable documents."""


def _unique_nonempty(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _merge_tag_scopes(
    scopes: Sequence[TagKnowledgeScope],
) -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {}
    for scope in scopes:
        if not scope.knowledge_base_id:
            continue
        target = merged.setdefault(scope.knowledge_base_id, [])
        target.extend(scope.tag_ids)
        merged[scope.knowledge_base_id] = list(_unique_nonempty(target))
    return {kb_id: tuple(tag_ids) for kb_id, tag_ids in merged.items()}


class KnowledgeSearchTargetBuilder:
    """Group requested KB, document, and tag scopes by owning tenant."""

    def __init__(self, access: KnowledgeSearchTargetAccess, caller_tenant_id: int) -> None:
        self._access = access
        self._caller_tenant_id = caller_tenant_id

    def build(
        self,
        retrieval_tenant_id: int,
        knowledge_base_ids: Sequence[str],
        knowledge_ids: Sequence[str],
        tag_scopes: Sequence[TagKnowledgeScope] = (),
    ) -> tuple[KnowledgeSearchTarget, ...]:
        targets: list[KnowledgeSearchTarget] = []
        tag_ids_by_kb = _merge_tag_scopes(tag_scopes)
        kb_ids_to_fetch = _unique_nonempty(
            (*knowledge_base_ids, *tag_ids_by_kb.keys())
        )
        kb_by_id: dict[str, Mapping[str, Any]] = {}
        if kb_ids_to_fetch:
            try:
                rows = self._access.get_knowledge_bases_by_ids_only(kb_ids_to_fetch)
            except Exception:
                # Go deliberately continues: missing KB metadata uses caller scope.
                rows = ()
            for row in rows:
                kb_id = str(row.get("id") or "")
                if kb_id:
                    kb_by_id[kb_id] = row

        kb_tenant_by_id: dict[str, int] = {}

        def resolve_kb_tenant(kb_id: str) -> int:
            if kb_id in kb_tenant_by_id:
                return kb_tenant_by_id[kb_id]
            # This caller-tenant fallback for missing KB metadata matches Go.
            resolved_tenant_id = self._caller_tenant_id
            kb = kb_by_id.get(kb_id)
            if kb is not None:
                resolved_tenant_id = 0
                owner_tenant_id = int(kb.get("tenant_id") or 0)
                try:
                    if self._access.can_read_knowledge_base(kb_id, owner_tenant_id):
                        resolved_tenant_id = owner_tenant_id
                except Exception:
                    pass
            kb_tenant_by_id[kb_id] = resolved_tenant_id
            return resolved_tenant_id

        full_kb_set = set(knowledge_base_ids)
        for kb_id in knowledge_base_ids:
            tenant_id = resolve_kb_tenant(kb_id)
            if not tenant_id or tag_ids_by_kb.get(kb_id):
                continue
            targets.append(
                KnowledgeSearchTarget(
                    knowledge_base_id=kb_id,
                    tenant_id=tenant_id,
                    target_type="knowledge_base",
                )
            )

        kb_to_knowledge_ids: dict[str, list[str]] = {}
        if knowledge_ids:
            try:
                rows = self._access.get_knowledge_batch_with_shared_access(
                    retrieval_tenant_id, knowledge_ids
                )
            except Exception:
                # Go keeps already-built full-KB targets and skips remaining scopes.
                return tuple(targets)
            for row in rows:
                kb_id = str(row.get("knowledge_base_id") or "")
                knowledge_id = str(row.get("id") or "")
                if not kb_id or not knowledge_id:
                    continue
                kb_tenant_by_id.setdefault(kb_id, int(row.get("tenant_id") or 0))
                if kb_id in full_kb_set and not tag_ids_by_kb.get(kb_id):
                    continue
                kb_to_knowledge_ids.setdefault(kb_id, []).append(knowledge_id)

        for kb_id, ids in kb_to_knowledge_ids.items():
            if tag_ids_by_kb.get(kb_id):
                continue
            tenant_id = kb_tenant_by_id.get(kb_id) or retrieval_tenant_id
            targets.append(
                KnowledgeSearchTarget(
                    knowledge_base_id=kb_id,
                    tenant_id=tenant_id,
                    target_type="knowledge",
                    knowledge_ids=_unique_nonempty(ids),
                    disable_recall_thresholds=True,
                )
            )

        for kb_id, tag_ids in tag_ids_by_kb.items():
            if not kb_id or not tag_ids:
                continue
            tenant_id = resolve_kb_tenant(kb_id)
            if not tenant_id:
                continue
            kb = kb_by_id.get(kb_id)
            explicit_ids = _unique_nonempty(kb_to_knowledge_ids.get(kb_id, ()))
            knowledge_type = str(kb.get("type") or "") if kb else ""

            if not kb or knowledge_type != "faq":
                try:
                    tagged_ids = self._access.list_knowledge_ids_by_tag_ids(
                        tenant_id, kb_id, tag_ids
                    )
                except Exception as exc:
                    raise KnowledgeSearchTargetBuildError(
                        f"resolve knowledge IDs for tag scope kb_id={kb_id}"
                    ) from exc
                if explicit_ids:
                    explicit_set = set(explicit_ids)
                    tagged_ids = tuple(item for item in tagged_ids if item in explicit_set)
                resolved_ids = _unique_nonempty(tagged_ids)
                if not resolved_ids:
                    continue
                targets.append(
                    KnowledgeSearchTarget(
                        knowledge_base_id=kb_id,
                        tenant_id=tenant_id,
                        target_type="knowledge",
                        knowledge_ids=resolved_ids,
                        scope_tag_ids=tag_ids,
                        disable_recall_thresholds=True,
                    )
                )
                continue

            targets.append(
                KnowledgeSearchTarget(
                    knowledge_base_id=kb_id,
                    tenant_id=tenant_id,
                    target_type="knowledge" if explicit_ids else "knowledge_base",
                    knowledge_ids=explicit_ids,
                    tag_ids=tag_ids,
                    scope_tag_ids=tag_ids,
                    disable_recall_thresholds=True,
                )
            )

        return tuple(targets)


__all__ = [
    "KnowledgeSearchTargetAccess",
    "KnowledgeSearchTargetBuildError",
    "KnowledgeSearchTargetBuilder",
]
