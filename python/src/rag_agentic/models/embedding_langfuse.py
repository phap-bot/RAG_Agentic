"""Langfuse tracing decorator ported from Tencent/WeKnora's Go embedder.

Source contract: ``internal/models/embedding/langfuse_wrapper.go``. The source
project's attribution and terms are retained in the repository LICENSE.
"""

from __future__ import annotations

from typing import Any

from opentelemetry import context as otel_context

from rag_agentic.models.embedding_contracts import EmbeddingImage
from rag_agentic.tracing.langfuse import (
    GenerationOptions,
    Manager,
    TokenUsage,
    get_manager,
)


def approximate_embedding_usage(texts: list[str]) -> TokenUsage | None:
    """Estimate provider tokens using the source's rune-count / 4 heuristic."""
    total = sum(len(text) // 4 + 1 for text in texts if text)
    if total == 0:
        return None
    return TokenUsage(input=total, total=total, unit="TOKENS")


def truncate_embedding_text(text: str, max_runes: int) -> str:
    if max_runes <= 0:
        return ""
    return text if len(text) <= max_runes else text[:max_runes] + "..."


def preview_texts(texts: list[str], limit: int = 5) -> list[str]:
    return [truncate_embedding_text(text, 120) for text in texts[:limit]]


def describe_images(images: list[EmbeddingImage]) -> list[str]:
    return [f"<{image.mime_type}, {len(image.data)} bytes>" for image in images]


def _dimensions(result) -> int:
    return len(result[0]) if result else 0


class LangfuseEmbedder:
    """Wrap an embedder and preserve its text, pool and image interfaces."""

    def __init__(self, inner, manager: Manager | None = None):
        self._inner = inner
        self._manager = manager

    @property
    def inner(self):
        return self._inner

    @property
    def manager(self) -> Manager | None:
        return self._manager or get_manager()

    def embed(self, text: str, *, cancellation_event=None):
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._inner.embed(text, cancellation_event=cancellation_event)
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="embedding.embed",
                model=self.get_model_name(),
                input=text,
                metadata={
                    "model_id": self.get_model_id(),
                    "dimensions": self.get_dimensions(),
                },
            ),
        )
        token = otel_context.attach(ctx)
        try:
            result = self._inner.embed(text, cancellation_event=cancellation_event)
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            otel_context.detach(token)
        output = None
        if result:
            output = {"dimensions": len(result), "vector_preview": result[:3]}
        generation.finish(output, approximate_embedding_usage([text]))
        return result

    def batch_embed(self, texts, *, cancellation_event=None):
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._inner.batch_embed(texts, cancellation_event=cancellation_event)
        values = list(texts)
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="embedding.batch_embed",
                model=self.get_model_name(),
                input={"count": len(values), "preview": preview_texts(values)},
                metadata={
                    "model_id": self.get_model_id(),
                    "dimensions": self.get_dimensions(),
                    "batch_size": len(values),
                },
            ),
        )
        token = otel_context.attach(ctx)
        try:
            result = self._inner.batch_embed(
                values, cancellation_event=cancellation_event
            )
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            otel_context.detach(token)
        output = None
        if result:
            output = {"count": len(result), "dimensions": _dimensions(result)}
        generation.finish(output, approximate_embedding_usage(values))
        return result

    def batch_embed_with_pool(self, texts, *, cancellation_event=None):
        method = getattr(self._inner, "batch_embed_with_pool", None)
        if method is None:
            return self.batch_embed(texts, cancellation_event=cancellation_event)
        return method(texts, model=self, cancellation_event=cancellation_event)

    def accepts_images(self) -> bool:
        method = getattr(self._inner, "accepts_images", None)
        return bool(method()) if method is not None else False

    def image_limits(self):
        method = getattr(self._inner, "image_limits", None)
        return method() if method is not None else None

    def batch_embed_images(self, images, *, cancellation_event=None):
        method = getattr(self._inner, "batch_embed_images", None)
        if method is None or not self.accepts_images():
            if method is not None:
                return method(images, cancellation_event=cancellation_event)
            raise NotImplementedError("embedding model does not accept image inputs")
        manager = self.manager
        if manager is None or not manager.enabled:
            return method(images, cancellation_event=cancellation_event)
        values = list(images)
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="embedding.batch_embed_images",
                model=self.get_model_name(),
                input={
                    "count": len(values),
                    "preview": preview_texts(describe_images(values)),
                },
                metadata={
                    "model_id": self.get_model_id(),
                    "dimensions": self.get_dimensions(),
                    "batch_size": len(values),
                },
            ),
        )
        token = otel_context.attach(ctx)
        try:
            result = method(values, cancellation_event=cancellation_event)
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            otel_context.detach(token)
        output = None
        if result:
            output = {"count": len(result), "dimensions": _dimensions(result)}
        # Image inputs have no token approximation: a synthetic cost would be
        # misleading in Langfuse's model-cost reports.
        generation.finish(output)
        return result

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def get_dimensions(self) -> int:
        return self._inner.get_dimensions()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def wrap_langfuse_embedder(embedder, manager: Manager | None = None):
    if embedder is None:
        return None
    active_manager = manager or get_manager()
    if active_manager is None or not active_manager.enabled:
        return embedder
    return LangfuseEmbedder(embedder, active_manager)


__all__ = [
    "LangfuseEmbedder",
    "approximate_embedding_usage",
    "describe_images",
    "preview_texts",
    "truncate_embedding_text",
    "wrap_langfuse_embedder",
]
