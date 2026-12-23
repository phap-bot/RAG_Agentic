"""Owner-scoped hybrid search over past conversation messages."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import logging
from typing import Protocol

from rag_agentic.models.conversation_search import ConversationSearchItem, ConversationSearchMessage


logger = logging.getLogger(__name__)
_RRF_K = 60.0


class ConversationSearchRepository(Protocol):
    def search_messages_by_keyword(
        self, tenant_id: int, owner_id: str, query: str, limit: int
    ) -> Sequence[ConversationSearchMessage]: ...

    def owned_session_ids(
        self, tenant_id: int, owner_id: str, session_ids: Sequence[str]
    ) -> set[str]: ...

    def get_messages_by_request_ids(
        self, session_id: str, request_ids: Sequence[str]
    ) -> Sequence[ConversationSearchMessage]: ...


class ConversationVectorSearch(Protocol):
    """Search the configured conversation-history KB and map its hits to messages."""

    def search_messages(self, query: str, limit: int) -> Sequence[ConversationSearchMessage]: ...


class ConversationSearchService(Protocol):
    def search_messages(
        self, query: str, *, tenant_id: int, owner_id: str, limit: int
    ) -> Sequence[ConversationSearchItem]: ...


class ConversationSearchApplicationService:
    """Port ``messageService.SearchMessages`` over message and vector ports."""

    def __init__(
        self,
        repository: ConversationSearchRepository,
        vector_search: ConversationVectorSearch | None = None,
    ) -> None:
        self._repository = repository
        self._vector_search = vector_search

    def search_messages(
        self,
        query: str,
        *,
        tenant_id: int,
        owner_id: str,
        limit: int,
    ) -> tuple[ConversationSearchItem, ...]:
        query = query.strip()
        if not query:
            raise ValueError("conversation search query is required")
        if tenant_id <= 0 or not owner_id:
            raise PermissionError("conversation search requires an authenticated tenant and owner")
        limit = max(1, min(limit, 20))

        keyword = tuple(
            self._repository.search_messages_by_keyword(
                tenant_id, owner_id, query, limit * 3
            )
        )
        vector: tuple[ConversationSearchMessage, ...] = ()
        if self._vector_search is not None:
            try:
                vector = tuple(self._vector_search.search_messages(query, limit))
            except Exception:
                # Hybrid conversation search retains keyword results when the
                # history KB or its embedding model is unavailable.
                logger.warning("conversation vector search unavailable; using keyword results", exc_info=True)

        ranked = _merge_rankings(keyword, vector)
        session_ids = tuple(dict.fromkeys(item.session_id for item in ranked if item.session_id))
        owned = self._repository.owned_session_ids(tenant_id, owner_id, session_ids)
        ranked = [item for item in ranked if item.session_id in owned]
        ranked = _fetch_partners(ranked, self._repository)
        return tuple(_group_messages(ranked)[:limit])


def _merge_rankings(
    keyword: Sequence[ConversationSearchMessage],
    vector: Sequence[ConversationSearchMessage],
) -> list[ConversationSearchMessage]:
    rows: dict[str, tuple[ConversationSearchMessage, float, str]] = {}
    for ranking, match_type in ((keyword, "keyword"), (vector, "vector")):
        for rank, item in enumerate(ranking, start=1):
            if not item.id:
                continue
            score = 1.0 / (_RRF_K + rank)
            previous = rows.get(item.id)
            if previous is None:
                rows[item.id] = (item, score, match_type)
            else:
                rows[item.id] = (previous[0], previous[1] + score, "hybrid")
    ordered = sorted(rows.values(), key=lambda row: -row[1])
    return [
        ConversationSearchMessage(
            id=item.id,
            session_id=item.session_id,
            session_title=item.session_title,
            request_id=item.request_id,
            role=item.role,
            content=item.content,
            created_at=item.created_at,
            score=score,
            match_type=match_type,
        )
        for item, score, match_type in ordered
    ]


def _fetch_partners(
    items: Sequence[ConversationSearchMessage],
    repository: ConversationSearchRepository,
) -> list[ConversationSearchMessage]:
    roles: dict[tuple[str, str], set[str]] = {}
    for item in items:
        if item.request_id and item.session_id:
            roles.setdefault((item.session_id, item.request_id), set()).add(item.role)
    ids = {item.id for item in items}
    grouped: dict[str, list[str]] = {}
    for (session_id, request_id), found_roles in roles.items():
        if "user" in found_roles and "assistant" in found_roles:
            continue
        grouped.setdefault(session_id, []).append(request_id)
    result = list(items)
    for session_id, request_ids in grouped.items():
        try:
            partners = repository.get_messages_by_request_ids(session_id, tuple(dict.fromkeys(request_ids)))
        except Exception:
            logger.warning("failed to load a conversation search partner", exc_info=True)
            continue
        for partner in partners:
            if partner.id and partner.id not in ids:
                ids.add(partner.id)
                result.append(partner)
    return result


def _group_messages(items: Sequence[ConversationSearchMessage]) -> list[ConversationSearchItem]:
    groups: dict[str, ConversationSearchItem] = {}
    order: list[str] = []
    for item in items:
        key = f"{item.session_id}\0{item.request_id}" if item.request_id else item.id
        group = groups.get(key)
        if group is None:
            group = ConversationSearchItem(
                session_id=item.session_id,
                session_title=item.session_title,
                created_at=item.created_at,
                query_content="",
                answer_content="",
                request_id=item.request_id,
                score=item.score,
                match_type=item.match_type,
            )
            groups[key] = group
            order.append(key)
        if item.role == "user":
            group = replace(group, query_content=item.content)
        elif item.role == "assistant":
            group = replace(group, answer_content=item.content)
        if item.score > group.score:
            group = replace(group, score=item.score)
        if group.match_type and item.match_type and group.match_type != item.match_type:
            group = replace(group, match_type="hybrid")
        elif not group.match_type:
            group = replace(group, match_type=item.match_type)
        if item.created_at < group.created_at:
            group = replace(group, created_at=item.created_at)
        groups[key] = group
    return [groups[key] for key in order]


__all__ = [
    "ConversationSearchApplicationService",
    "ConversationSearchItem",
    "ConversationSearchMessage",
    "ConversationSearchRepository",
    "ConversationSearchService",
    "ConversationVectorSearch",
]
