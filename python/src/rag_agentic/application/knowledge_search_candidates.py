"""Authorized hybrid candidate retrieval across configured vector stores.

This composes the catalog lookup, request planner, store grouping, bounded
fan-out, score normalization, and fusion used by Go's
``knowledgeBaseService.hybridSearchCandidates``. Concrete KB persistence,
model construction, and vector drivers are runtime adapters supplied by the
application.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from threading import Event
from time import monotonic
from typing import Callable, Protocol, Sequence

from rag_agentic.application.knowledge_search import (
    RetrievalConfig,
    SearchParams,
    initial_retrieval_depth,
)
from rag_agentic.application.knowledge_search_access import (
    KnowledgeBaseSharePermissionLookup,
    KnowledgeSearchAuthorizationContext,
)
from rag_agentic.application.knowledge_search_fanout import (
    ExecutableStoreGroup,
    RetrievalCancelledError,
    StoreRetriever,
    retrieve_from_store_groups,
)
from rag_agentic.application.knowledge_search_fusion import (
    RetrievalBatch,
    SearchIndexHit,
    fuse_retrieval_results,
)
from rag_agentic.application.knowledge_search_groups import (
    ImageRecall,
    group_knowledge_bases,
)
from rag_agentic.application.knowledge_search_plan import (
    KnowledgeBaseSearchInfo,
    RetrieverCapabilities,
    build_retrieval_requests,
)
from rag_agentic.application.model_service import ModelService
from rag_agentic.models.embedding_context import using_embed_input_type
from rag_agentic.models.embedding_contracts import EmbedInputType
from rag_agentic.application.knowledge_search_service import SearchHit

logger = logging.getLogger(__name__)
STORE_RESOLVE_TIMEOUT_SECONDS = 12.0


class KnowledgeSearchAccessDeniedError(PermissionError):
    """The authenticated caller cannot read one or more requested KBs."""


class IncompatibleEmbeddingModelsError(ValueError):
    """A multi-KB query spans embedding identities that cannot be compared."""


class QueryEmbeddingDimensionError(ValueError):
    """The model returned a vector incompatible with its configured index."""


class StoreBindingForbiddenError(PermissionError):
    """The caller cannot use the vector store bound to a requested KB."""


class StoreBindingNotFoundError(LookupError):
    """The configured vector store binding no longer resolves to a store."""


class StoreBindingUnavailableError(RuntimeError):
    """The configured vector store cannot currently be reached."""


class StoreOwnerTenantMissingError(RuntimeError):
    """Store resolution lacks the KB owner's tenant context."""


class KnowledgeSearchStoreBindingInvalidError(RuntimeError):
    """The KB's vector-store binding is invalid or not available to its owner."""


class KnowledgeSearchStoreUnavailableError(RuntimeError):
    """A bound vector store is temporarily unavailable."""


class KnowledgeBaseCatalog(Protocol):
    """Load requested KB metadata without applying execution-tenant filtering."""

    def get_by_ids(
        self,
        knowledge_base_ids: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> Sequence[KnowledgeBaseSearchInfo]: ...


class QueryEmbeddingProvider(Protocol):
    """Resolve caller-independent model facts and embed under the KB owner."""

    def embed_query(
        self,
        owner_tenant_id: int,
        knowledge_base: KnowledgeBaseSearchInfo,
        query: str,
        cancellation_event: Event | None = None,
    ) -> Sequence[float]: ...

    def accepts_images(
        self,
        knowledge_base: KnowledgeBaseSearchInfo,
        cancellation_event: Event | None = None,
    ) -> bool: ...

    def resolve_embedding_identity(
        self, owner_tenant_id: int, knowledge_base: KnowledgeBaseSearchInfo
    ) -> tuple[str, int]: ...


class ModelServiceQueryEmbeddingProvider:
    """Adapt tenant-scoped model construction to the search embedding port."""

    def __init__(self, model_service: ModelService) -> None:
        self._model_service = model_service

    def embed_query(
        self,
        owner_tenant_id: int,
        knowledge_base: KnowledgeBaseSearchInfo,
        query: str,
        cancellation_event: Event | None = None,
    ) -> Sequence[float]:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RetrievalCancelledError("embedding was cancelled")
        embedder = self._model_service.get_embedding_model_for_tenant(
            owner_tenant_id, knowledge_base.embedding_model_id
        )
        with using_embed_input_type(EmbedInputType.QUERY):
            return tuple(
                embedder.embed(query, cancellation_event=cancellation_event)
            )

    def accepts_images(
        self,
        knowledge_base: KnowledgeBaseSearchInfo,
        cancellation_event: Event | None = None,
    ) -> bool:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RetrievalCancelledError("image capability lookup was cancelled")
        embedder = self._model_service.get_embedding_model_for_tenant(
            knowledge_base.tenant_id, knowledge_base.embedding_model_id
        )
        return bool(embedder.accepts_images())

    def resolve_embedding_identity(
        self, owner_tenant_id: int, knowledge_base: KnowledgeBaseSearchInfo
    ) -> tuple[str, int]:
        identity = self._model_service.resolve_embedding_identity(
            owner_tenant_id, knowledge_base.embedding_model_id
        )
        return identity.key, identity.dimension


class ChunkImageReader(Protocol):
    """Read source image bytes for the already-authorized hydrated search hit."""

    def read_chunk_image(
        self,
        tenant_id: int,
        result: SearchHit,
        cancellation_event: Event | None,
    ) -> bytes: ...


@dataclass(frozen=True, slots=True)
class ResolvedKnowledgeSearchEngine:
    capabilities: RetrieverCapabilities
    retriever: StoreRetriever


class KnowledgeSearchEngineResolver(Protocol):
    """Resolve a store with its owning tenant, including the environment store."""

    def resolve(
        self,
        owner_tenant_id: int,
        store_id: str,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None = None,
    ) -> ResolvedKnowledgeSearchEngine: ...


RetrievalConfigProvider = Callable[[int], RetrievalConfig | None]


class KnowledgeSearchCandidateCoordinator:
    """Run the authorized, multi-store Go hybrid-retrieval policy in Python."""

    def __init__(
        self,
        catalog: KnowledgeBaseCatalog,
        embedding_provider: QueryEmbeddingProvider,
        engine_resolver: KnowledgeSearchEngineResolver,
        *,
        image_reader: ChunkImageReader | None = None,
        share_lookup: KnowledgeBaseSharePermissionLookup | None = None,
        retrieval_config_provider: RetrievalConfigProvider | None = None,
    ) -> None:
        self._catalog = catalog
        self._embedding_provider = embedding_provider
        self._engine_resolver = engine_resolver
        self._image_reader = image_reader
        self._share_lookup = share_lookup
        self._retrieval_config_provider = retrieval_config_provider

    def hybrid_search_candidates(
        self,
        tenant_id: int,
        knowledge_base_id: str,
        params: SearchParams,
        *,
        authorization_context: KnowledgeSearchAuthorizationContext | None = None,
        cancellation_event: Event | None = None,
    ) -> tuple[SearchIndexHit, ...]:
        """Authorize the complete scope before resolving models or stores."""
        if authorization_context is None:
            return ()
        self._raise_if_cancelled(cancellation_event)

        search_ids = params.knowledge_base_ids or (knowledge_base_id,)
        knowledge_bases = tuple(
            self._catalog.get_by_ids(
                search_ids, cancellation_event=cancellation_event
            )
        )
        if not knowledge_bases:
            raise LookupError("knowledge base not found")

        policy = authorization_context.build_policy(self._share_lookup)
        if any(
            not policy.can_read(kb.id, kb.tenant_id)
            for kb in knowledge_bases
        ):
            raise KnowledgeSearchAccessDeniedError("knowledge base access denied")

        primary = next(
            (kb for kb in knowledge_bases if kb.id == knowledge_base_id), None
        )
        if primary is None:
            raise LookupError("knowledge base not found")

        knowledge_bases = self._resolve_embedding_identities(
            knowledge_bases, cancellation_event
        )
        self._validate_embedding_identity(knowledge_bases)
        depth = initial_retrieval_depth(params.match_count, len(search_ids))
        effective_params = self._with_query_embedding(
            primary, knowledge_bases, params, cancellation_event
        )

        store_ids = {kb.id: kb.vector_store_id for kb in knowledge_bases}
        store_groups = group_knowledge_bases(knowledge_bases, store_ids)
        executable_groups = []
        image_model = self._image_embedding_kb(
            knowledge_bases, effective_params.disable_vector_match
        )
        images_supported = False
        if image_model is not None:
            try:
                images_supported = self._embedding_provider.accepts_images(
                    image_model, cancellation_event
                )
            except Exception:
                logger.warning(
                    "image recall model capability lookup failed; using text-only recall",
                    exc_info=True,
                )

        resolve_deadline = monotonic() + STORE_RESOLVE_TIMEOUT_SECONDS
        for group in store_groups:
            self._raise_if_cancelled(cancellation_event)
            remaining = resolve_deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("store engine resolution timed out")
            engine = self._resolve_engine(
                group.owner_tenant_id,
                group.store_id,
                timeout_seconds=remaining,
                cancellation_event=cancellation_event,
            )
            requests = build_retrieval_requests(
                primary,
                group.knowledge_bases,
                effective_params,
                depth,
                engine.capabilities,
            )
            image_ids = frozenset(
                kb.id
                for kb in group.knowledge_bases
                if images_supported and kb.image_vector_enabled
            )
            image_recall = ImageRecall(
                knowledge_base_ids=image_ids,
                vector_threshold=params.vector_threshold,
            )
            executable_groups.append(
                ExecutableStoreGroup(
                    group=group,
                    base_requests=requests,
                    retriever=engine.retriever,
                    image_recall=image_recall,
                    top_k=depth,
                )
            )

        if not executable_groups or all(
            not group.base_requests for group in executable_groups
        ):
            return ()

        batches = retrieve_from_store_groups(
            executable_groups,
            top_k=depth,
            cancellation_event=cancellation_event,
        )
        retrieval_batches = tuple(
            RetrievalBatch(batch.retriever_type, batch.hits) for batch in batches
        )
        retrieval_config = (
            self._retrieval_config_provider(tenant_id)
            if self._retrieval_config_provider is not None
            else None
        )
        return fuse_retrieval_results(retrieval_batches, retrieval_config)

    def _resolve_engine(
        self,
        owner_tenant_id: int,
        store_id: str,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None,
    ) -> ResolvedKnowledgeSearchEngine:
        try:
            return self._engine_resolver.resolve(
                owner_tenant_id,
                store_id,
                timeout_seconds=timeout_seconds,
                cancellation_event=cancellation_event,
            )
        except StoreBindingForbiddenError as exc:
            raise KnowledgeSearchStoreBindingInvalidError(
                "vector store bound to the knowledge base is not available"
            ) from exc
        except StoreOwnerTenantMissingError as exc:
            raise KnowledgeSearchStoreBindingInvalidError(
                "tenant information missing in context"
            ) from exc
        except (
            StoreBindingNotFoundError,
            StoreBindingUnavailableError,
            TimeoutError,
        ) as exc:
            raise KnowledgeSearchStoreUnavailableError(
                "vector store is currently unavailable"
            ) from exc

    def read_chunk_image(
        self,
        tenant_id: int,
        result: SearchHit,
        cancellation_event: Event | None,
    ) -> bytes:
        """Delegate image bytes to the separately migrated resource reader."""
        if self._image_reader is None:
            raise NotImplementedError("search image reader is not configured")
        return self._image_reader.read_chunk_image(
            tenant_id, result, cancellation_event
        )

    def _resolve_embedding_identities(
        self,
        knowledge_bases: Sequence[KnowledgeBaseSearchInfo],
        cancellation_event: Event | None,
    ) -> tuple[KnowledgeBaseSearchInfo, ...]:
        resolver = getattr(self._embedding_provider, "resolve_embedding_identity", None)
        if resolver is None:
            return tuple(knowledge_bases)
        resolved = []
        cache: dict[tuple[int, str], tuple[str, int]] = {}
        for kb in knowledge_bases:
            if cancellation_event is not None and cancellation_event.is_set():
                raise RetrievalCancelledError("retrieval was cancelled")
            if not kb.embedding_model_id:
                resolved.append(kb)
                continue
            ref = (kb.tenant_id, kb.embedding_model_id)
            if ref not in cache:
                try:
                    cache[ref] = resolver(kb.tenant_id, kb)
                except Exception:
                    logger.warning(
                        "failed to resolve KB embedding identity tenant_id=%s model_id=%s",
                        kb.tenant_id,
                        kb.embedding_model_id,
                        exc_info=True,
                    )
                    cache[ref] = (kb.embedding_model_id, 0)
            identity, dimension = cache[ref]
            resolved.append(
                replace(
                    kb,
                    embedding_identity=identity or kb.embedding_model_id,
                    embedding_dimension=dimension,
                )
            )
        return tuple(resolved)

    @staticmethod
    def _validate_embedding_identity(
        knowledge_bases: Sequence[KnowledgeBaseSearchInfo],
    ) -> None:
        identities = {
            (kb.embedding_identity or kb.embedding_model_id)
            for kb in knowledge_bases
            if kb.embedding_model_id
        }
        if len(identities) > 1:
            raise IncompatibleEmbeddingModelsError(
                "selected knowledge bases use different embedding models; "
                "multi-KB search requires every knowledge base to share a single embedding model"
            )

    def _with_query_embedding(
        self,
        primary: KnowledgeBaseSearchInfo,
        knowledge_bases: Sequence[KnowledgeBaseSearchInfo],
        params: SearchParams,
        cancellation_event: Event | None,
    ) -> SearchParams:
        self._raise_if_cancelled(cancellation_event)
        if params.query_embedding or params.disable_vector_match:
            return params
        embedding_kb = primary if primary.has_embedding() else next(
            (kb for kb in knowledge_bases if kb.has_embedding()), None
        )
        if embedding_kb is None:
            return params
        vector = tuple(
            self._embedding_provider.embed_query(
                embedding_kb.tenant_id,
                embedding_kb,
                params.query_text,
                cancellation_event=cancellation_event,
            )
        )
        if (
            vector
            and embedding_kb.embedding_dimension > 0
            and len(vector) != embedding_kb.embedding_dimension
        ):
            raise QueryEmbeddingDimensionError(
                "query embedding dimension does not match the configured model"
            )
        return replace(params, query_embedding=vector)

    @staticmethod
    def _raise_if_cancelled(cancellation_event: Event | None) -> None:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RetrievalCancelledError("retrieval was cancelled")

    @staticmethod
    def _image_embedding_kb(
        knowledge_bases: Sequence[KnowledgeBaseSearchInfo], vector_disabled: bool
    ) -> KnowledgeBaseSearchInfo | None:
        if vector_disabled:
            return None
        return next(
            (
                kb
                for kb in knowledge_bases
                if kb.image_vector_enabled and kb.has_embedding()
            ),
            None,
        )


__all__ = [
    "IncompatibleEmbeddingModelsError",
    "ChunkImageReader",
    "KnowledgeBaseCatalog",
    "KnowledgeSearchAccessDeniedError",
    "KnowledgeSearchCandidateCoordinator",
    "KnowledgeSearchEngineResolver",
    "KnowledgeSearchStoreBindingInvalidError",
    "KnowledgeSearchStoreUnavailableError",
    "ModelServiceQueryEmbeddingProvider",
    "QueryEmbeddingDimensionError",
    "QueryEmbeddingProvider",
    "ResolvedKnowledgeSearchEngine",
    "STORE_RESOLVE_TIMEOUT_SECONDS",
    "StoreBindingForbiddenError",
    "StoreBindingNotFoundError",
    "StoreBindingUnavailableError",
    "StoreOwnerTenantMissingError",
]
