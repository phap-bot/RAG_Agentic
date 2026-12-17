"""Run the ordered chat retrieval merge pipeline over Python search hits."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging

from rag_agentic.application.chat_citation_sources import (
    ChatCitationSourceExpander,
    CitationChunkStorage,
)
from rag_agentic.application.chat_faq_answers import FAQAnswerPopulator
from rag_agentic.application.chat_merge_deduplication import (
    deduplicate_chat_results,
    remove_partial_overlaps,
)
from rag_agentic.application.chat_merge_history import (
    ChatMergeHistoryTurn,
    inject_history_references,
)
from rag_agentic.application.chat_merge_selection import select_chat_merge_inputs
from rag_agentic.application.chat_merge_overlaps import group_and_merge_current_content
from rag_agentic.application.chat_neighbor_expansion import ChatNeighborExpander
from rag_agentic.application.chat_parent_expansion import ChatParentChunkExpander
from rag_agentic.application.chat_references import ChatReference
from rag_agentic.application.knowledge_search_service import SearchHit

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ChatMergeResult:
    """Merged model-facing references plus fallback-cut accounting."""

    references: tuple[ChatReference, ...]
    truncation_candidates: int | None = None


class ChatMergeOrchestrator:
    """Execute Go PluginMerge's retrieval selection and merge stages in order."""

    def __init__(self, storage: CitationChunkStorage) -> None:
        self._storage = storage

    def merge(
        self,
        tenant_id: int,
        search_results: Sequence[SearchHit],
        rerank_results: Sequence[SearchHit] = (),
        *,
        rerank_top_k: int = 0,
        history: Sequence[ChatMergeHistoryTurn] = (),
        query: str = "",
        rewrite_query: str = "",
        retrieval_needed: bool = True,
    ) -> ChatMergeResult:
        """Merge ranked retrieval evidence and recover citeable source bodies."""
        if not retrieval_needed:
            return ChatMergeResult((), 0)
        selection = select_chat_merge_inputs(rerank_results, search_results, rerank_top_k)
        current = selection.results
        current = deduplicate_chat_results(current)
        current = inject_history_references(
            history,
            current,
            rewrite_query=rewrite_query,
            query=query,
        )
        if not current:
            return ChatMergeResult((), selection.truncation_candidates)

        parent_expander = ChatParentChunkExpander(self._storage)
        faq_populator = FAQAnswerPopulator(self._storage)
        neighbor_expander = ChatNeighborExpander(self._storage)
        current = parent_expander.expand(tenant_id, current)
        current = group_and_merge_current_content(current)
        current = faq_populator.populate(tenant_id, current)
        current = neighbor_expander.expand(tenant_id, current)
        current = group_and_merge_current_content(current)
        current = deduplicate_chat_results(current)
        current = remove_partial_overlaps(current)

        references = tuple(ChatReference.from_search_hit(hit) for hit in current)
        references = ChatCitationSourceExpander(self._storage).attach(tenant_id, references)
        return ChatMergeResult(
            tuple(reference for reference in references if reference is not None),
            selection.truncation_candidates,
        )


__all__ = ["ChatMergeOrchestrator", "ChatMergeResult"]
