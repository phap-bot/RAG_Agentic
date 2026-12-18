"""Bounded SQL provenance reads for graph search results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.repository.knowledge_search import (
    KnowledgeSearchStorageError,
    search_chunks,
    search_knowledges,
)

logger = logging.getLogger(__name__)

GRAPH_SEARCH_MAX_EVIDENCE = 512
GRAPH_SEARCH_MAX_CONTENT_RUNES = 2000
GRAPH_SEARCH_MAX_TITLE_RUNES = 512


@dataclass(frozen=True, slots=True)
class GraphSearchSourceChunk:
    """A public-safe source projection with internal scope for verification."""

    id: str
    knowledge_id: str
    title: str
    content: str
    chunk_index: int
    start_at: int
    end_at: int
    tenant_id: int
    knowledge_base_id: str
    content_truncated: bool = False
    title_truncated: bool = False


class SQLGraphSearchEvidenceRepository:
    """Load only enabled, live, indexed source chunks for a workspace KB."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_graph_source_chunks(
        self, tenant_id: int, knowledge_base_id: str, ids: Sequence[str]
    ) -> tuple[GraphSearchSourceChunk, ...]:
        if tenant_id <= 0 or not knowledge_base_id or len(ids) > GRAPH_SEARCH_MAX_EVIDENCE:
            raise ValueError("invalid graph evidence scope or budget")
        unique_ids = tuple(dict.fromkeys(item for item in ids if item))
        if not unique_ids:
            return ()
        content_limit = GRAPH_SEARCH_MAX_CONTENT_RUNES + 1
        title_limit = GRAPH_SEARCH_MAX_TITLE_RUNES + 1
        statement = (
            select(
                search_chunks.c.id,
                search_chunks.c.tenant_id,
                search_chunks.c.knowledge_base_id,
                search_chunks.c.knowledge_id,
                search_chunks.c.chunk_index,
                search_chunks.c.start_at,
                search_chunks.c.end_at,
                func.substr(search_chunks.c.content, 1, content_limit).label("content"),
                func.substr(search_knowledges.c.title, 1, title_limit).label("title"),
            )
            .select_from(
                search_chunks.join(
                    search_knowledges,
                    and_(
                        search_knowledges.c.id == search_chunks.c.knowledge_id,
                        search_knowledges.c.tenant_id == search_chunks.c.tenant_id,
                        search_knowledges.c.knowledge_base_id
                        == search_chunks.c.knowledge_base_id,
                    ),
                )
            )
            .where(
                search_chunks.c.tenant_id == tenant_id,
                search_chunks.c.knowledge_base_id == knowledge_base_id,
                search_chunks.c.id.in_(unique_ids),
                search_chunks.c.deleted_at.is_(None),
                search_chunks.c.is_enabled.is_(True),
                or_(search_chunks.c.index_status == "ready", search_chunks.c.index_status == ""),
                search_knowledges.c.deleted_at.is_(None),
                search_knowledges.c.enable_status == "enabled",
                search_knowledges.c.parse_status != "deleting",
            )
            .order_by(search_chunks.c.id.asc())
        )
        try:
            with self._sessions() as session:
                rows = session.execute(statement).mappings().all()
        except Exception as exc:
            logger.warning(
                "failed to validate graph source chunks tenant_id=%s kb_id=%s",
                tenant_id,
                knowledge_base_id,
                exc_info=True,
            )
            raise KnowledgeSearchStorageError("validate graph source chunks") from exc

        output: list[GraphSearchSourceChunk] = []
        for row in rows:
            content, content_truncated = _clip(
                str(row["content"] or ""), GRAPH_SEARCH_MAX_CONTENT_RUNES
            )
            title, title_truncated = _clip(
                str(row["title"] or ""), GRAPH_SEARCH_MAX_TITLE_RUNES
            )
            output.append(
                GraphSearchSourceChunk(
                    id=str(row["id"]),
                    knowledge_id=str(row["knowledge_id"]),
                    title=title,
                    content=content,
                    chunk_index=int(row["chunk_index"] or 0),
                    start_at=int(row["start_at"] or 0),
                    end_at=int(row["end_at"] or 0),
                    tenant_id=int(row["tenant_id"]),
                    knowledge_base_id=str(row["knowledge_base_id"]),
                    content_truncated=content_truncated,
                    title_truncated=title_truncated,
                )
            )
        return tuple(output)


def _clip(value: str, limit: int) -> tuple[str, bool]:
    if len(value) > limit:
        return value[:limit], True
    return value, False


__all__ = [
    "GRAPH_SEARCH_MAX_EVIDENCE",
    "GraphSearchSourceChunk",
    "SQLGraphSearchEvidenceRepository",
]
