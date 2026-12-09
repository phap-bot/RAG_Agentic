"""Context for choosing the retrieval side of an embedding pair.

Ports the query marker from ``internal/types/context_helpers.go``. It is a
context variable so thread-pool work can preserve the caller's query/document
choice through ``contextvars.copy_context``.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Iterator

from rag_agentic.models.embedding_contracts import EmbedInputType


_input_type: ContextVar[EmbedInputType] = ContextVar(
    "rag_agentic_embedding_input_type", default=EmbedInputType.DOCUMENT
)


def current_embed_input_type() -> EmbedInputType:
    return _input_type.get()


@contextmanager
def using_embed_input_type(kind: EmbedInputType | str) -> Iterator[None]:
    """Temporarily mark embedding calls as document or query vectors."""
    token: Token[EmbedInputType] = _input_type.set(EmbedInputType(str(kind)))
    try:
        yield
    finally:
        _input_type.reset(token)
