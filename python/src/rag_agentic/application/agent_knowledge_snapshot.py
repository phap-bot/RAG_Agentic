"""Per-agent-turn KB metadata snapshot with Go-compatible lookup fallback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
from typing import Any, Protocol


logger = logging.getLogger(__name__)
AGENT_KB_METADATA_BATCH_SIZE = 500


class AgentKnowledgeBaseRepository(Protocol):
    """Metadata reads used by agent tool filtering and prompt construction."""

    def get_knowledge_bases_by_ids_only(
        self, knowledge_base_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...

    def get_knowledge_base_by_id(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...

    def get_knowledge_base_by_id_for_tenant(
        self, knowledge_base_id: str, tenant_id: int
    ) -> Mapping[str, Any] | None: ...

    def get_knowledge_base_by_id_only(self, knowledge_base_id: str) -> Mapping[str, Any] | None: ...


class KnowledgeBaseSnapshotLookupError(RuntimeError):
    """The authoritative batch omitted an ID or no fallback reader exists."""


class AgentKnowledgeBaseSnapshot:
    """Cache one turn's KB metadata and preserve batch/fallback semantics.

    A successful batch is authoritative, including missing IDs. Per-ID reads
    are enabled only when a batch failed; successful fallback reads are cached
    so tool registration and prompt construction share the same result.
    """

    def __init__(
        self,
        repository: AgentKnowledgeBaseRepository | None,
        *,
        by_id: Mapping[str, Mapping[str, Any]] | None = None,
        fallback: bool = False,
    ) -> None:
        self._repository = repository
        self._by_id = dict(by_id or {})
        self._fallback = fallback

    @classmethod
    def load(
        cls,
        repository: AgentKnowledgeBaseRepository | None,
        knowledge_base_ids: Sequence[str],
    ) -> AgentKnowledgeBaseSnapshot:
        ids = tuple(dict.fromkeys(knowledge_base_ids))
        snapshot = cls(repository, fallback=not ids or repository is None)
        if not ids or repository is None:
            return snapshot

        for start in range(0, len(ids), AGENT_KB_METADATA_BATCH_SIZE):
            batch = ids[start : start + AGENT_KB_METADATA_BATCH_SIZE]
            try:
                rows = repository.get_knowledge_bases_by_ids_only(batch)
            except Exception:
                logger.warning(
                    "agent KB batch lookup failed for %d item(s); enabling per-ID fallback",
                    len(batch),
                    exc_info=True,
                )
                snapshot._fallback = True
                continue
            for row in rows or ():
                if isinstance(row, Mapping) and row.get("id"):
                    snapshot._by_id[str(row["id"])] = row
        return snapshot

    def resolve(
        self,
        knowledge_base_id: str,
        *,
        tenant_scoped: bool,
        tenant_id: int | None = None,
    ) -> Mapping[str, Any] | None:
        """Resolve cached metadata or use the matching Go fallback path."""
        if knowledge_base_id in self._by_id:
            return self._by_id[knowledge_base_id]
        if not self._fallback:
            raise KnowledgeBaseSnapshotLookupError(
                f"knowledge base {knowledge_base_id} was not returned by the metadata batch"
            )
        if self._repository is None:
            raise KnowledgeBaseSnapshotLookupError(
                f"knowledge base repository is unavailable for {knowledge_base_id}"
            )

        if tenant_scoped and tenant_id is not None:
            scoped_lookup = getattr(self._repository, "get_knowledge_base_by_id_for_tenant", None)
            if scoped_lookup is not None:
                row = scoped_lookup(knowledge_base_id, tenant_id)
                if isinstance(row, Mapping):
                    self._by_id[knowledge_base_id] = row
                    return row
                return None

        method_name = "get_knowledge_base_by_id" if tenant_scoped else "get_knowledge_base_by_id_only"
        lookup = getattr(self._repository, method_name, None)
        if lookup is None:
            raise KnowledgeBaseSnapshotLookupError(
                f"knowledge base repository cannot resolve {knowledge_base_id}"
            )

        row = lookup(knowledge_base_id)
        if isinstance(row, Mapping):
            self._by_id[knowledge_base_id] = row
            return row
        return None


__all__ = [
    "AGENT_KB_METADATA_BATCH_SIZE",
    "AgentKnowledgeBaseRepository",
    "AgentKnowledgeBaseSnapshot",
    "KnowledgeBaseSnapshotLookupError",
]
