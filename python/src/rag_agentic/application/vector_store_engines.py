"""Tenant-aware retrieval engine registry and knowledge-search adapter.

This ports the store and environment engine paths from Go's retriever
``registry.go``, ``ownership.go``, and ``factory.go``. Vector database drivers
remain injected adapters: this module owns selection, tenant checks, rebuild
coordination, and error classification rather than driver-specific I/O.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
import logging
from threading import Event, RLock, Timer
import time
from typing import Callable, Mapping, Protocol, Sequence

from rag_agentic.application.knowledge_search_candidates import (
    KnowledgeSearchEngineResolver,
    ResolvedKnowledgeSearchEngine,
    StoreBindingForbiddenError,
    StoreBindingNotFoundError,
    StoreBindingUnavailableError,
    StoreOwnerTenantMissingError,
)
from rag_agentic.application.knowledge_search_fanout import (
    GroupRetrieveOutcome,
    RetrievalCancelledError,
)
from rag_agentic.application.knowledge_search_plan import (
    KEYWORD_RETRIEVER,
    VECTOR_RETRIEVER,
    RetrieverCapabilities,
    RetrievalRequest,
)

logger = logging.getLogger(__name__)
ENGINE_BUILD_TIMEOUT_SECONDS = 10.0
ENGINE_BUILD_FAILURE_COOLDOWN_SECONDS = 30.0
_WAIT_POLL_SECONDS = 0.025


class RetrievalEngine(Protocol):
    """Driver adapter exposed to the application registry."""

    def engine_type(self) -> str: ...

    def support(self) -> Sequence[str]: ...

    def retrieve(
        self,
        requests: Sequence[RetrievalRequest],
        *,
        timeout_seconds: float,
        cancellation_event: Event,
    ) -> GroupRetrieveOutcome: ...


class VectorStoreRepository(Protocol):
    def get_by_id(self, tenant_id: int, store_id: str) -> Mapping[str, object] | None: ...


EngineFactory = Callable[[Mapping[str, object], float, Event], RetrievalEngine]


@dataclass(frozen=True, slots=True)
class EngineBinding:
    """One engine/retriever pair selected by a tenant's effective config."""

    engine_type: str
    retriever_type: str


class CompositeRetrieveEngine:
    """Route each retrieval request to its configured engine and retain partial results."""

    def __init__(self, bindings: Sequence[tuple[RetrievalEngine, str]]) -> None:
        self._bindings = tuple(bindings)

    def support(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(retriever_type for _, retriever_type in self._bindings))

    def retrieve(
        self,
        requests: Sequence[RetrievalRequest],
        *,
        timeout_seconds: float,
        cancellation_event: Event,
    ) -> GroupRetrieveOutcome:
        if not requests:
            return GroupRetrieveOutcome()
        if timeout_seconds <= 0:
            return GroupRetrieveOutcome(error=TimeoutError("retrieval timed out"))

        executor = ThreadPoolExecutor(
            max_workers=len(requests), thread_name_prefix="retrieval-engine"
        )
        try:
            futures: list[Future[GroupRetrieveOutcome]] = []
            failures: list[Exception] = []
            results = []
            for request in requests:
                engine = next(
                    (
                        candidate
                        for candidate, retriever_type in self._bindings
                        if retriever_type == request.retriever_type
                    ),
                    None,
                )
                if engine is None:
                    failures.append(
                        ValueError(
                            f"retriever type {request.retriever_type} is not configured"
                        )
                    )
                    continue
                futures.append(
                    executor.submit(
                        engine.retrieve,
                        (request,),
                        timeout_seconds=timeout_seconds,
                        cancellation_event=cancellation_event,
                    )
                )

            deadline = time.monotonic() + timeout_seconds
            for future in futures:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failures.append(TimeoutError("retrieval timed out"))
                    cancellation_event.set()
                    continue
                try:
                    outcome = future.result(timeout=remaining)
                except FutureTimeout:
                    failures.append(TimeoutError("retrieval timed out"))
                    cancellation_event.set()
                    continue
                except Exception as exc:
                    failures.append(exc)
                    continue
                results.extend(outcome.results)
                if outcome.error is not None:
                    failures.append(outcome.error)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        return GroupRetrieveOutcome(
            results=tuple(results),
            error=failures[0] if failures else None,
        )


class RetrieveEngineRegistry:
    """Keep environment engines and tenant-bound store engines in separate indexes."""

    def __init__(
        self,
        store_repository: VectorStoreRepository | None = None,
        engine_factory: EngineFactory | None = None,
        *,
        build_timeout_seconds: float = ENGINE_BUILD_TIMEOUT_SECONDS,
        failure_cooldown_seconds: float = ENGINE_BUILD_FAILURE_COOLDOWN_SECONDS,
        max_build_workers: int = 16,
    ) -> None:
        if build_timeout_seconds <= 0 or failure_cooldown_seconds < 0:
            raise ValueError("engine timeouts must be positive")
        self._store_repository = store_repository
        self._engine_factory = engine_factory
        self._build_timeout = build_timeout_seconds
        self._failure_cooldown = failure_cooldown_seconds
        self._engines_by_type: dict[str, RetrievalEngine] = {}
        self._engines_by_store: dict[str, RetrievalEngine] = {}
        self._generation: dict[str, int] = {}
        self._failed_until: dict[str, float] = {}
        self._flights: dict[tuple[int, str], Future[RetrievalEngine]] = {}
        self._lock = RLock()
        self._executor = ThreadPoolExecutor(
            max_workers=max_build_workers, thread_name_prefix="vector-store-engine"
        )

    def register(self, engine: RetrievalEngine) -> None:
        engine_type = engine.engine_type()
        with self._lock:
            if engine_type in self._engines_by_type:
                raise ValueError(f"retrieval engine {engine_type} already registered")
            self._engines_by_type[engine_type] = engine

    def get_retrieve_engine_service(self, engine_type: str) -> RetrievalEngine:
        with self._lock:
            engine = self._engines_by_type.get(engine_type)
        if engine is None:
            raise LookupError(f"retrieval engine {engine_type} not found")
        return engine

    def get_all_retrieve_engine_services(self) -> tuple[RetrievalEngine, ...]:
        with self._lock:
            return tuple(self._engines_by_type.values())

    def register_with_store_id(self, store_id: str, engine: RetrievalEngine) -> None:
        with self._lock:
            self._engines_by_store[store_id] = engine
            self._generation[store_id] = self._generation.get(store_id, 0) + 1

    def get_by_store_id(self, store_id: str) -> RetrievalEngine:
        with self._lock:
            engine = self._engines_by_store.get(store_id)
        if engine is None:
            raise StoreBindingNotFoundError("vector store engine not registered")
        return engine

    def unregister_by_store_id(self, store_id: str) -> None:
        with self._lock:
            self._engines_by_store.pop(store_id, None)
            self._generation[store_id] = self._generation.get(store_id, 0) + 1
            self._failed_until.pop(store_id, None)

    def get_or_load_by_store_id(
        self,
        tenant_id: int,
        store_id: str,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None = None,
    ) -> RetrievalEngine:
        if timeout_seconds <= 0:
            raise TimeoutError("vector store engine resolution timed out")
        try:
            return self.get_by_store_id(store_id)
        except StoreBindingNotFoundError:
            pass
        if self._store_repository is None or self._engine_factory is None:
            raise StoreBindingNotFoundError("vector store engine not registered")

        key = (tenant_id, store_id)
        with self._lock:
            cached = self._engines_by_store.get(store_id)
            if cached is not None:
                return cached
            if time.monotonic() < self._failed_until.get(store_id, 0.0):
                raise StoreBindingUnavailableError("vector store engine unavailable")
            future = self._flights.get(key)
            if future is None:
                generation = self._generation.get(store_id, 0)
                build_cancel = Event()
                future = self._executor.submit(
                    self._build_store_engine,
                    tenant_id,
                    store_id,
                    generation,
                    build_cancel,
                )
                self._flights[key] = future
                future.add_done_callback(
                    lambda completed, flight_key=key: self._forget_flight(
                        flight_key, completed
                    )
                )

        deadline = time.monotonic() + min(timeout_seconds, self._build_timeout)
        while True:
            if cancellation_event is not None and cancellation_event.is_set():
                raise RetrievalCancelledError("store engine resolution was cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("vector store engine resolution timed out")
            try:
                return future.result(timeout=min(remaining, _WAIT_POLL_SECONDS))
            except FutureTimeout:
                continue
            except (StoreBindingNotFoundError, StoreBindingUnavailableError):
                raise
            except Exception as exc:
                logger.exception(
                    "vector store engine rebuild failed",
                    extra={"tenant_id": tenant_id, "store_id": store_id},
                )
                raise StoreBindingUnavailableError(
                    "vector store engine unavailable"
                ) from exc

    def _build_store_engine(
        self,
        tenant_id: int,
        store_id: str,
        generation: int,
        cancellation_event: Event,
    ) -> RetrievalEngine:
        assert self._store_repository is not None
        assert self._engine_factory is not None
        timer = Timer(self._build_timeout, cancellation_event.set)
        timer.daemon = True
        timer.start()
        try:
            try:
                store = self._store_repository.get_by_id(tenant_id, store_id)
            except Exception as exc:
                logger.exception(
                    "vector store metadata lookup failed",
                    extra={"tenant_id": tenant_id, "store_id": store_id},
                )
                raise StoreBindingUnavailableError(
                    "vector store engine unavailable"
                ) from exc
            if store is None:
                raise StoreBindingNotFoundError("vector store not found")
            if cancellation_event.is_set():
                raise StoreBindingUnavailableError("vector store engine unavailable")

            try:
                engine = self._engine_factory(
                    store, self._build_timeout, cancellation_event
                )
            except Exception as exc:
                with self._lock:
                    self._failed_until[store_id] = (
                        time.monotonic() + self._failure_cooldown
                    )
                logger.exception(
                    "vector store engine factory failed",
                    extra={"tenant_id": tenant_id, "store_id": store_id},
                )
                raise StoreBindingUnavailableError(
                    "vector store engine unavailable"
                ) from exc
        finally:
            timer.cancel()

        if engine is None or cancellation_event.is_set():
            raise StoreBindingUnavailableError("vector store engine unavailable")
        with self._lock:
            if self._generation.get(store_id, 0) != generation:
                raise StoreBindingUnavailableError("vector store engine unavailable")
            self._engines_by_store[store_id] = engine
            self._failed_until.pop(store_id, None)
        return engine

    def _forget_flight(
        self, key: tuple[int, str], completed: Future[RetrievalEngine]
    ) -> None:
        with self._lock:
            if self._flights.get(key) is completed:
                del self._flights[key]

    def create_environment_engine(
        self, bindings: Sequence[EngineBinding]
    ) -> CompositeRetrieveEngine:
        selected: list[tuple[RetrievalEngine, str]] = []
        for binding in bindings:
            engine = self.get_retrieve_engine_service(binding.engine_type)
            if binding.retriever_type not in engine.support():
                raise ValueError(
                    f"engine {binding.engine_type} does not support {binding.retriever_type}"
                )
            selected.append((engine, binding.retriever_type))
        return CompositeRetrieveEngine(selected)

    def close(self) -> None:
        """Stop background rebuild workers during application shutdown."""
        self._executor.shutdown(wait=False, cancel_futures=True)


EnvironmentBindingsProvider = Callable[[int], Sequence[EngineBinding]]


class VectorStoreKnowledgeSearchResolver(KnowledgeSearchEngineResolver):
    """Verify store ownership, resolve its engine, and adapt Go engine capabilities."""

    def __init__(
        self,
        repository: VectorStoreRepository,
        registry: RetrieveEngineRegistry,
        environment_bindings: EnvironmentBindingsProvider | None = None,
    ) -> None:
        self._repository = repository
        self._registry = registry
        self._environment_bindings = environment_bindings

    def resolve(
        self,
        owner_tenant_id: int,
        store_id: str,
        *,
        timeout_seconds: float,
        cancellation_event: Event | None = None,
    ) -> ResolvedKnowledgeSearchEngine:
        if owner_tenant_id <= 0:
            raise StoreOwnerTenantMissingError()
        if cancellation_event is not None and cancellation_event.is_set():
            raise RetrievalCancelledError("store resolution was cancelled")
        if store_id:
            try:
                store = self._repository.get_by_id(owner_tenant_id, store_id)
            except Exception as exc:
                raise StoreBindingUnavailableError(
                    "vector store engine unavailable"
                ) from exc
            if store is None:
                raise StoreBindingForbiddenError("vector store access denied")
            engine = self._registry.get_or_load_by_store_id(
                owner_tenant_id,
                store_id,
                timeout_seconds=timeout_seconds,
                cancellation_event=cancellation_event,
            )
        else:
            if self._environment_bindings is None:
                raise StoreBindingUnavailableError("environment engines unavailable")
            try:
                bindings = self._environment_bindings(owner_tenant_id)
                engine = self._registry.create_environment_engine(bindings)
            except Exception as exc:
                raise StoreBindingUnavailableError(
                    "environment engines unavailable"
                ) from exc

        supported = set(engine.support())
        return ResolvedKnowledgeSearchEngine(
            capabilities=RetrieverCapabilities(
                vector=VECTOR_RETRIEVER in supported,
                keyword=KEYWORD_RETRIEVER in supported,
            ),
            retriever=engine,
        )


__all__ = [
    "ENGINE_BUILD_FAILURE_COOLDOWN_SECONDS",
    "ENGINE_BUILD_TIMEOUT_SECONDS",
    "CompositeRetrieveEngine",
    "EngineBinding",
    "EngineFactory",
    "RetrieveEngineRegistry",
    "RetrievalEngine",
    "VectorStoreKnowledgeSearchResolver",
    "VectorStoreRepository",
]
