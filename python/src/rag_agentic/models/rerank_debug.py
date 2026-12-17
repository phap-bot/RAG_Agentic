"""Opt-in per-call debug records for remote rerank models.

Ports ``internal/models/rerank/llm_debug.go`` and ``logging.go`` from
Tencent/WeKnora; see the repository LICENSE.
"""

from __future__ import annotations

import time

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.models.llm_debug import (
    LLMCallRecord,
    LLMDebugLogger,
    RecordSection,
    truncate_runes,
)
from rag_agentic.models.rerank_contracts import RankResult
from rag_agentic.models.rerank_langfuse import describe_rerank_images


def build_rerank_record(
    model: str,
    query: str,
    documents: list[str],
    results: list[RankResult] | None,
    error: BaseException | None,
    duration_seconds: float,
) -> LLMCallRecord:
    record = LLMCallRecord("Rerank", model, duration_seconds)
    record.sections.append(RecordSection("Query", query))
    document_lines = [f"count={len(documents)}\n"]
    for index, document in enumerate(documents):
        preview = truncate_runes(document.replace("\n", "\\n"), 200)
        document_lines.append(
            f"[{index}] (len={len(document)}) {preview}\n"
        )
    record.sections.append(RecordSection("Documents", "".join(document_lines)))

    if results is not None:
        result_lines = [f"count={len(results)}\n"]
        for result in results:
            preview = truncate_runes(
                result.document.text.replace("\n", "\\n"), 200
            )
            result_lines.append(
                f"  [{result.index}] score={result.relevance_score:.6f}  {preview}\n"
            )
        record.sections.append(RecordSection("Results", "".join(result_lines)))
    if error is not None:
        record.error = str(error)
    return record


class RerankDebugClient:
    """Record rerank calls when the shared private debug logger is enabled."""

    def __init__(self, inner, logger: LLMDebugLogger):
        self._inner = inner
        self._logger = logger

    @property
    def inner(self):
        return self._inner

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def max_passage_runes(self, query: str) -> int:
        method = getattr(self._inner, "max_passage_runes", None)
        return method(query) if callable(method) else 0

    def accepts_images(self) -> bool:
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if callable(method) else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if callable(method) else None

    def rerank(self, query: str, documents: list[str], *, cancellation_event=None):
        started = time.monotonic()
        results = None
        error = None
        try:
            results = self._inner.rerank(
                query, documents, cancellation_event=cancellation_event
            )
            return results
        except Exception as exc:
            error = exc
            raise
        finally:
            self._logger.log(
                build_rerank_record(
                    self.get_model_name(),
                    query,
                    documents,
                    results,
                    error,
                    time.monotonic() - started,
                )
            )

    def rerank_images(
        self,
        query: str,
        images: list[EmbeddingImage],
        *,
        cancellation_event=None,
    ):
        method = getattr(self._inner, "rerank_images", None)
        if method is None or not self.accepts_images():
            raise NotImplementedError("rerank model does not accept images")
        results = None
        error = None
        described = describe_rerank_images(images)
        try:
            results = method(query, images, cancellation_event=cancellation_event)
            return results
        except Exception as exc:
            error = exc
            raise
        finally:
            self._logger.log(
                build_rerank_record(
                    self.get_model_name(), query, described, results, error, 0.0
                )
            )

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


__all__ = ["RerankDebugClient", "build_rerank_record"]
