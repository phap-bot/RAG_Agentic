"""Build engine-neutral retrieval requests for one knowledge-base store group.

This ports the per-group parameter routing from
``internal/application/service/knowledgebase_search.go``. Engine creation,
tenant authorization, and vector-store execution remain outside this planner.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from rag_agentic.application.knowledge_search import SearchParams


FAQ_KNOWLEDGE_TYPE = "faq"
VECTOR_RETRIEVER = "vector"
KEYWORD_RETRIEVER = "keywords"


@dataclass(frozen=True, slots=True)
class KnowledgeBaseSearchInfo:
    """KB metadata used for authorization and retrieval planning.

    ``embedding_identity`` is the resolved name, endpoint, and configured
    vector dimension used to compare cross-tenant models. Adapters should set
    it from the model service; the model ID is the Go-compatible fallback
    when resolution fails.
    """

    id: str
    tenant_id: int
    knowledge_type: str = "document"
    embedding_model_id: str = ""
    vector_enabled: bool = False
    keyword_enabled: bool = False
    question_generation_enabled: bool = False
    vector_store_id: str | None = None
    embedding_identity: str = ""
    embedding_dimension: int = 0
    image_vector_enabled: bool = False

    def has_embedding(self) -> bool:
        return self.vector_enabled and bool(self.embedding_model_id)

    def excludes_generated_questions(self) -> bool:
        return (
            self.knowledge_type != FAQ_KNOWLEDGE_TYPE
            and not self.question_generation_enabled
        )


@dataclass(frozen=True, slots=True)
class RetrieverCapabilities:
    """Capabilities exposed by a resolved retrieval engine."""

    vector: bool = False
    keyword: bool = False


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """Common request shape consumed by vector or keyword engine adapters."""

    query: str
    knowledge_base_ids: tuple[str, ...]
    top_k: int
    threshold: float
    retriever_type: str
    knowledge_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()
    embedding: tuple[float, ...] = ()
    knowledge_type: str = ""
    exclude_generated_question_kb_ids: tuple[str, ...] = ()


QueryEmbeddingResolver = Callable[[KnowledgeBaseSearchInfo], Sequence[float]]


def build_retrieval_requests(
    primary: KnowledgeBaseSearchInfo,
    group_knowledge_bases: Sequence[KnowledgeBaseSearchInfo],
    params: SearchParams,
    top_k: int,
    capabilities: RetrieverCapabilities,
    *,
    resolve_embedding: QueryEmbeddingResolver | None = None,
) -> tuple[RetrievalRequest, ...]:
    """Route KBs to document/FAQ vector indexes and document keyword recall.

    The primary KB selects the embedding identity. FAQ routing, keyword
    eligibility, and generated-question exclusions are per KB. A precomputed
    query embedding is reused; otherwise the supplied resolver runs once.
    """
    faq_vector_ids: list[str] = []
    document_vector_ids: list[str] = []
    document_keyword_ids: list[str] = []
    question_generation_off_ids: list[str] = []

    for kb in group_knowledge_bases:
        if kb.excludes_generated_questions():
            question_generation_off_ids.append(kb.id)
        if kb.has_embedding():
            target = faq_vector_ids if kb.knowledge_type == FAQ_KNOWLEDGE_TYPE else document_vector_ids
            target.append(kb.id)
        if kb.keyword_enabled and kb.knowledge_type != FAQ_KNOWLEDGE_TYPE:
            document_keyword_ids.append(kb.id)

    requests: list[RetrievalRequest] = []
    if (
        capabilities.vector
        and not params.disable_vector_match
        and (document_vector_ids or faq_vector_ids)
    ):
        embedding = tuple(params.query_embedding)
        if not embedding:
            embedding_kb = primary if primary.has_embedding() else next(
                (kb for kb in group_knowledge_bases if kb.has_embedding()), None
            )
            if embedding_kb is None:
                raise ValueError("vector retrieval requires an embedding-enabled knowledge base")
            if resolve_embedding is None:
                raise ValueError("vector retrieval requires a query embedding or resolver")
            embedding = tuple(resolve_embedding(embedding_kb))

        def append_vector(ids: list[str], knowledge_type: str = "") -> None:
            if not ids:
                return
            requests.append(
                RetrievalRequest(
                    query=params.query_text,
                    embedding=embedding,
                    knowledge_base_ids=tuple(ids),
                    top_k=top_k,
                    threshold=params.vector_threshold,
                    retriever_type=VECTOR_RETRIEVER,
                    knowledge_ids=params.knowledge_ids,
                    tag_ids=params.tag_ids,
                    knowledge_type=knowledge_type,
                    exclude_generated_question_kb_ids=_matching_ids(
                        ids, question_generation_off_ids
                    ),
                )
            )

        append_vector(document_vector_ids)
        append_vector(faq_vector_ids, FAQ_KNOWLEDGE_TYPE)

    if (
        capabilities.keyword
        and not params.disable_keywords_match
        and document_keyword_ids
    ):
        requests.append(
            RetrievalRequest(
                query=params.query_text,
                knowledge_base_ids=tuple(document_keyword_ids),
                top_k=top_k,
                threshold=params.keyword_threshold,
                retriever_type=KEYWORD_RETRIEVER,
                knowledge_ids=params.knowledge_ids,
                tag_ids=params.tag_ids,
                exclude_generated_question_kb_ids=_matching_ids(
                    document_keyword_ids, question_generation_off_ids
                ),
            )
        )
    return tuple(requests)


def _matching_ids(searched: Sequence[str], excluded: Sequence[str]) -> tuple[str, ...]:
    excluded_set = set(excluded)
    return tuple(identifier for identifier in searched if identifier in excluded_set)


__all__ = [
    "FAQ_KNOWLEDGE_TYPE",
    "KEYWORD_RETRIEVER",
    "VECTOR_RETRIEVER",
    "KnowledgeBaseSearchInfo",
    "RetrievalRequest",
    "RetrieverCapabilities",
    "build_retrieval_requests",
]
