"""Langfuse rerank decorator ported from Tencent/WeKnora's Go wrapper.

Source contract: ``internal/models/rerank/langfuse_wrapper.go`` and
``internal/models/rerank/image.go``. See the repository LICENSE for source
attribution and license terms.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import context as otel_context

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.rerank_contracts import RankResult
from rag_agentic.tracing.langfuse import (
    GenerationOptions,
    Manager,
    TokenUsage,
    get_manager,
)

_PREVIEW_DOCUMENTS = 8
_MAX_SUMMARIZED_SCORES = 50


def truncate_rerank_text(text: str, max_runes: int) -> str:
    if len(text) <= max_runes:
        return text
    return text[:max_runes] + "..."


def preview_documents(
    documents: list[str], limit: int = _PREVIEW_DOCUMENTS
) -> list[dict]:
    return [
        {
            "index": index,
            "preview": truncate_rerank_text(text, 160),
            "length": len(text),
        }
        for index, text in enumerate(documents[:limit])
    ]


def summarize_results(
    results: list[RankResult], documents: list[str], limit: int = _MAX_SUMMARIZED_SCORES
) -> list[dict]:
    summary = []
    for position, result in enumerate(results[:limit], start=1):
        row = {
            "rank": position,
            "index": result.index,
            "model_score": result.relevance_score,
        }
        if 0 <= result.index < len(documents):
            row["preview"] = truncate_rerank_text(documents[result.index], 160)
        summary.append(row)
    return summary


def score_stats(results: list[RankResult]) -> dict | None:
    if not results:
        return None
    scores = [item.relevance_score for item in results]
    return {"min": min(scores), "max": max(scores), "avg": sum(scores) / len(scores)}


def approximate_rerank_usage(query: str, documents: list[str]) -> TokenUsage:
    total = len(query) // 4 + 1
    total += sum(len(document) // 4 + 1 for document in documents)
    return TokenUsage(input=total, total=total, unit="TOKENS")


def describe_rerank_images(images: list[EmbeddingImage]) -> list[str]:
    return [f"<{image.mime_type}, {len(image.data)} bytes>" for image in images]


def _output(results: list[RankResult], documents: list[str]) -> dict:
    output = {
        "results": summarize_results(results, documents),
        "total_count": len(results),
        "score_stats": score_stats(results),
    }
    if len(results) > _MAX_SUMMARIZED_SCORES:
        output["truncated"] = len(results) - _MAX_SUMMARIZED_SCORES
    return output


class LangfuseReranker:
    """Observe text and image rerank requests while forwarding model contracts."""

    def __init__(self, inner, manager: Manager | None = None):
        self._inner = inner
        self._manager = manager

    @property
    def inner(self):
        return self._inner

    @property
    def manager(self) -> Manager | None:
        return self._manager or get_manager()

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def max_passage_runes(self, query: str) -> int:
        method = getattr(self._inner, "max_passage_runes", None)
        return method(query) if callable(method) else 0

    def rerank(self, query: str, documents: list[str], *, cancellation_event=None):
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._inner.rerank(
                query, documents, cancellation_event=cancellation_event
            )
        total_chars = len(query) + sum(len(document) for document in documents)
        average_document_chars = (
            sum(len(document) for document in documents) // len(documents)
            if documents
            else 0
        )
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="rerank",
                model=self.get_model_name(),
                input={
                    "query": query,
                    "document_count": len(documents),
                    "documents_preview": preview_documents(documents),
                },
                metadata={
                    "model_id": self.get_model_id(),
                    "num_queries": 1,
                    "total_chars": total_chars,
                    "avg_doc_chars": average_document_chars,
                },
            ),
        )
        token = otel_context.attach(ctx)
        try:
            results = self._inner.rerank(
                query, documents, cancellation_event=cancellation_event
            )
        except BaseException as error:
            generation.finish(
                _output([], documents),
                approximate_rerank_usage(query, documents),
                error,
            )
            raise
        finally:
            otel_context.detach(token)
        generation.finish(
            _output(results, documents), approximate_rerank_usage(query, documents)
        )
        return results

    def accepts_images(self) -> bool:
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if callable(method) else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if callable(method) else None

    def rerank_images(
        self, query: str, images: list[EmbeddingImage], *, cancellation_event=None
    ):
        method = getattr(self._inner, "rerank_images", None)
        if method is None or not self.accepts_images():
            if method is not None:
                return method(query, images, cancellation_event=cancellation_event)
            raise NotImplementedError("rerank model does not accept images")
        manager = self.manager
        if manager is None or not manager.enabled:
            return method(query, images, cancellation_event=cancellation_event)
        described = describe_rerank_images(images)
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="rerank.images",
                model=self.get_model_name(),
                input={
                    "query": query,
                    "document_count": len(images),
                    "images": preview_documents(described),
                },
                metadata={"model_id": self.get_model_id()},
            ),
        )
        token = otel_context.attach(ctx)
        try:
            results = method(query, images, cancellation_event=cancellation_event)
        except BaseException as error:
            generation.finish(_output([], described), error=error)
            raise
        finally:
            otel_context.detach(token)
        generation.finish(_output(results, described))
        return results

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def wrap_langfuse_reranker(reranker, manager: Manager | None = None):
    if reranker is None:
        return None
    active_manager = manager or get_manager()
    if active_manager is None or not active_manager.enabled:
        return reranker
    return LangfuseReranker(reranker, active_manager)


__all__ = [
    "LangfuseReranker",
    "approximate_rerank_usage",
    "describe_rerank_images",
    "preview_documents",
    "score_stats",
    "summarize_results",
    "truncate_rerank_text",
    "wrap_langfuse_reranker",
]
