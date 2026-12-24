"""Rerank chat retrieval hits and preserve graceful fallback behavior.

Ports ``PluginRerank`` from ``internal/application/service/chat_pipeline/rerank.go``.
Scoring and result selection are delegated to the shared ``reranking`` unit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import json
import logging
from threading import Event
from typing import Any, Callable, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import (
    CHUNK_RERANK,
    ERR_SEARCH_NOTHING,
    EventType,
    NextPlugin,
    PluginError,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.reranking import (
    DEFAULT_FALLBACK_MIN_SCORE,
    DEFAULT_MAX_CANDIDATES,
    RerankDocument,
    RerankOptions,
    image_keep_score_for,
    rerank,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ChatRerankDiagnostics:
    """Observed outcome for one chat rerank stage."""

    applied: bool = False
    outcome: str = ""
    model_id: str = ""
    threshold: float = 0.0
    effective_threshold: float = 0.0
    top_score: float = 0.0
    candidate_count: int = 0
    result_count: int = 0
    images_scored: int = 0
    images_kept: int = 0
    error: str = ""


ImageLoader = Callable[[SearchHit, Event | None], bytes]


class QuestionGenerationKnowledgeBaseReader(Protocol):
    """Read the live KB switches that control generated-question passages."""

    def get_knowledge_bases_by_ids_only(
        self, knowledge_base_ids: Sequence[str]
    ) -> Sequence[Mapping[str, Any]]: ...


class ChatRerankPlugin:
    """Apply model reranking to search results and continue on model failure."""

    def __init__(
        self,
        event_manager: Any | None,
        model_service: Any,
        *,
        image_loader: ImageLoader | None = None,
        knowledge_base_reader: QuestionGenerationKnowledgeBaseReader | None = None,
    ) -> None:
        self._model_service = model_service
        self._image_loader = image_loader
        self._knowledge_base_reader = knowledge_base_reader
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [CHUNK_RERANK]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.needs_retrieval():
            return next_plugin()

        candidates = list(chat_manage.search_result)
        diagnostics = ChatRerankDiagnostics(
            model_id=chat_manage.rerank_model_id,
            threshold=chat_manage.rerank_threshold,
            effective_threshold=chat_manage.rerank_threshold,
            candidate_count=len(candidates),
            result_count=len(candidates),
        )
        chat_manage.rerank_diagnostics = diagnostics
        if not candidates:
            chat_manage.rerank_diagnostics = replace(diagnostics, outcome="no_candidates")
            return next_plugin()
        if not chat_manage.rewrite_query.strip():
            chat_manage.rerank_diagnostics = replace(diagnostics, outcome="no_query")
            return next_plugin()
        if not chat_manage.rerank_model_id:
            chat_manage.rerank_diagnostics = replace(diagnostics, outcome="no_model")
            return next_plugin()

        try:
            model = self._model_service.get_rerank_model(
                chat_manage.tenant_id, chat_manage.rerank_model_id
            )
        except Exception as exc:
            logger.warning(
                "chat rerank model unavailable model_id=%s: %s",
                chat_manage.rerank_model_id,
                exc,
            )
            chat_manage.rerank_diagnostics = replace(
                diagnostics, outcome="model_unavailable", error=str(exc)
            )
            return next_plugin()

        by_id = {candidate.id: candidate for candidate in candidates}

        def load_image(document: RerankDocument, cancellation: Event | None) -> bytes:
            if self._image_loader is None:
                raise RuntimeError("chat rerank image loader is unavailable")
            candidate = by_id.get(document.id)
            if candidate is None:
                raise ValueError(f"rerank candidate {document.id!r} disappeared")
            return self._image_loader(candidate, cancellation)

        skip_generated_questions = self._disabled_question_generation_kb_ids(candidates)
        rerank_input = [
            RerankDocument(
                id=candidate.id,
                passage=replace(
                    candidate.passage,
                    skip_generated_questions=(
                        candidate.knowledge_base_id in skip_generated_questions
                    ),
                ),
                score=candidate.score,
                match_type=candidate.match_type,
                vector_score=candidate.vector_score,
                knowledge_id=candidate.knowledge_id,
                knowledge_source=candidate.knowledge_source,
                metadata=dict(candidate.metadata) if candidate.metadata is not None else None,
            )
            for candidate in candidates
        ]
        top_k = max(1, chat_manage.rerank_top_k)
        explicit_scope = any(
            bool(
                target.get("disable_recall_thresholds", False)
                if isinstance(target, dict)
                else getattr(target, "disable_recall_thresholds", False)
            )
            for target in chat_manage.search_targets
            if target is not None
        )
        result = rerank(
            model,
            chat_manage.rewrite_query,
            rerank_input,
            RerankOptions(
                threshold=chat_manage.rerank_threshold,
                top_k=top_k,
                max_candidates=max(DEFAULT_MAX_CANDIDATES, chat_manage.rerank_top_k),
                fallback_min_score=(
                    float("-inf") if explicit_scope else DEFAULT_FALLBACK_MIN_SCORE
                ),
                faq_score_boost=(chat_manage.faq_score_boost if chat_manage.faq_priority_enabled else 0.0),
                load_image=load_image if self._image_loader is not None else None,
                image_keep_score=image_keep_score_for(chat_manage.vector_threshold),
            ),
            cancellation_event=chat_manage.cancellation_event,
        )

        engine_diag = result.diagnostics
        chat_manage.rerank_diagnostics = ChatRerankDiagnostics(
            applied=engine_diag.applied,
            outcome=engine_diag.outcome,
            model_id=chat_manage.rerank_model_id,
            threshold=engine_diag.threshold,
            effective_threshold=engine_diag.effective_threshold,
            top_score=engine_diag.top_score,
            candidate_count=engine_diag.candidate_count,
            result_count=engine_diag.result_count,
            images_scored=engine_diag.images_scored,
            images_kept=engine_diag.images_kept,
            error=engine_diag.error,
        )

        if engine_diag.outcome == "model_error":
            chat_manage.search_result = [
                candidates[index]
                for index in result.indices
                if 0 <= index < len(candidates)
            ]
            return next_plugin()

        reranked: list[SearchHit] = []
        for input_index, scored in zip(result.indices, result.results):
            if scored is None or not 0 <= input_index < len(candidates):
                continue
            original = candidates[input_index]
            reranked.append(
                replace(
                    original,
                    score=scored.score,
                    metadata=(dict(scored.metadata) if scored.metadata is not None else None),
                )
            )
        chat_manage.rerank_result = reranked
        if len(reranked) < len(candidates):
            chat_manage.record_retrieval_cut("rerank", len(candidates))
        if not reranked:
            return ERR_SEARCH_NOTHING
        return next_plugin()

    def _disabled_question_generation_kb_ids(
        self, candidates: Sequence[SearchHit]
    ) -> set[str]:
        reader = self._knowledge_base_reader
        knowledge_base_ids = tuple(
            dict.fromkeys(
                candidate.knowledge_base_id
                for candidate in candidates
                if candidate.knowledge_base_id
            )
        )
        if reader is None or not knowledge_base_ids:
            return set()
        try:
            records = reader.get_knowledge_bases_by_ids_only(knowledge_base_ids)
        except Exception as exc:
            # Go leaves the transient skip flag unset when the live-config
            # lookup fails, so the rerank path remains available.
            logger.warning("generated-question KB settings unavailable: %s", exc)
            return set()

        disabled: set[str] = set()
        for record in records:
            knowledge_base_id = str(record.get("id") or "")
            if not knowledge_base_id or str(record.get("type") or "").casefold() == "faq":
                continue
            config = record.get("question_generation_config")
            if isinstance(config, (str, bytes)):
                try:
                    config = json.loads(config)
                except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
                    continue
            if config is None:
                disabled.add(knowledge_base_id)
            elif isinstance(config, Mapping) and config.get("enabled") is not True:
                disabled.add(knowledge_base_id)
        return disabled


__all__ = [
    "ChatRerankDiagnostics",
    "ChatRerankPlugin",
    "QuestionGenerationKnowledgeBaseReader",
]
