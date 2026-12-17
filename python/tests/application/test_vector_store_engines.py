from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest

from rag_agentic.application.knowledge_search_candidates import (
    StoreBindingForbiddenError,
    StoreBindingNotFoundError,
    StoreBindingUnavailableError,
    StoreOwnerTenantMissingError,
)
from rag_agentic.application.knowledge_search_fanout import GroupRetrieveOutcome
from rag_agentic.application.knowledge_search_plan import RetrievalRequest
from rag_agentic.application.vector_store_engines import (
    EngineBinding,
    RetrieveEngineRegistry,
    VectorStoreKnowledgeSearchResolver,
)


class FakeRepository:
    def __init__(self, stores=None, error=None):
        self.stores = stores or {}
        self.error = error
        self.calls = []

    def get_by_id(self, tenant_id, store_id):
        self.calls.append((tenant_id, store_id))
        if self.error is not None:
            raise self.error
        return self.stores.get((tenant_id, store_id))


class FakeEngine:
    def __init__(self, engine_type="qdrant", supported=("vector",)):
        self._engine_type = engine_type
        self._supported = tuple(supported)
        self.calls = []
        self.outcome = GroupRetrieveOutcome()

    def engine_type(self):
        return self._engine_type

    def support(self):
        return self._supported

    def retrieve(self, requests, *, timeout_seconds, cancellation_event):
        self.calls.append((tuple(requests), timeout_seconds, cancellation_event))
        return self.outcome


def test_registry_keeps_environment_and_store_entries_separate():
    registry = RetrieveEngineRegistry()
    env_engine = FakeEngine("qdrant")
    store_engine = FakeEngine("qdrant")
    registry.register(env_engine)
    registry.register_with_store_id("store-1", store_engine)

    assert registry.get_retrieve_engine_service("qdrant") is env_engine
    assert registry.get_all_retrieve_engine_services() == (env_engine,)
    assert registry.get_by_store_id("store-1") is store_engine
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeEngine("qdrant"))
    registry.close()


def test_store_rebuild_is_tenant_scoped_and_concurrent_misses_build_once():
    store = {"id": "store-1", "tenant_id": 7}
    repository = FakeRepository({(7, "store-1"): store})
    entered = Event()
    release = Event()
    built = []

    def factory(config, _timeout, _cancel):
        built.append(config)
        entered.set()
        assert release.wait(2)
        return FakeEngine()

    registry = RetrieveEngineRegistry(repository, factory)
    try:
        with ThreadPoolExecutor(max_workers=3) as callers:
            first = callers.submit(
                registry.get_or_load_by_store_id, 7, "store-1", timeout_seconds=1
            )
            assert entered.wait(1)
            second = callers.submit(
                registry.get_or_load_by_store_id, 7, "store-1", timeout_seconds=1
            )
            time.sleep(0.05)
            release.set()
            first_engine = first.result(timeout=1)
            second_engine = second.result(timeout=1)

        assert first_engine is second_engine
        assert built == [store]
        assert repository.calls == [(7, "store-1")]
    finally:
        release.set()
        registry.close()


def test_cancelled_waiter_does_not_cancel_shared_rebuild():
    repository = FakeRepository({(7, "store-1"): {"id": "store-1"}})
    entered = Event()
    release = Event()
    leader_cancel = Event()
    calls = []

    def factory(_config, _timeout, _cancel):
        calls.append(1)
        entered.set()
        assert release.wait(2)
        return FakeEngine()

    registry = RetrieveEngineRegistry(repository, factory)
    try:
        with ThreadPoolExecutor(max_workers=2) as callers:
            leader = callers.submit(
                registry.get_or_load_by_store_id,
                7,
                "store-1",
                timeout_seconds=1,
                cancellation_event=leader_cancel,
            )
            assert entered.wait(1)
            waiter = callers.submit(
                registry.get_or_load_by_store_id,
                7,
                "store-1",
                timeout_seconds=1,
            )
            time.sleep(0.05)
            leader_cancel.set()
            with pytest.raises(Exception, match="cancelled"):
                leader.result(timeout=1)
            release.set()
            engine = waiter.result(timeout=1)
        assert isinstance(engine, FakeEngine)
        assert calls == [1]
    finally:
        release.set()
        registry.close()


@pytest.mark.parametrize("mutation", ["register", "unregister"])
def test_store_mutation_during_build_prevents_stale_publish(mutation):
    repository = FakeRepository({(7, "store-1"): {"id": "store-1"}})
    entered = Event()
    release = Event()
    registry = RetrieveEngineRegistry(
        repository,
        lambda _config, _timeout, _cancel: (
            entered.set(), release.wait(2), FakeEngine()
        )[2],
    )
    registered = FakeEngine("elasticsearch")
    try:
        with ThreadPoolExecutor(max_workers=1) as callers:
            pending = callers.submit(
                registry.get_or_load_by_store_id, 7, "store-1", timeout_seconds=1
            )
            assert entered.wait(1)
            if mutation == "register":
                registry.register_with_store_id("store-1", registered)
            else:
                registry.unregister_by_store_id("store-1")
            release.set()
            with pytest.raises(StoreBindingUnavailableError):
                pending.result(timeout=1)
        if mutation == "register":
            assert registry.get_by_store_id("store-1") is registered
        else:
            with pytest.raises(StoreBindingNotFoundError):
                registry.get_by_store_id("store-1")
    finally:
        release.set()
        registry.close()


def test_factory_error_enters_cooldown_and_does_not_leak_cause():
    repository = FakeRepository({(7, "store-1"): {"id": "store-1"}})
    attempts = []

    def factory(_config, _timeout, _cancel):
        attempts.append(1)
        raise RuntimeError("secret endpoint detail")

    registry = RetrieveEngineRegistry(repository, factory)
    try:
        with pytest.raises(StoreBindingUnavailableError) as first:
            registry.get_or_load_by_store_id(7, "store-1", timeout_seconds=1)
        with pytest.raises(StoreBindingUnavailableError) as second:
            registry.get_or_load_by_store_id(7, "store-1", timeout_seconds=1)
        assert "secret endpoint" not in str(first.value)
        assert "secret endpoint" not in str(second.value)
        assert attempts == [1]
    finally:
        registry.close()


def test_resolver_verifies_ownership_before_using_registered_engine():
    repository = FakeRepository({(7, "store-1"): {"id": "store-1"}})
    registry = RetrieveEngineRegistry(repository, lambda *_: FakeEngine())
    engine = FakeEngine(supported=("vector", "keywords"))
    registry.register_with_store_id("store-1", engine)
    resolver = VectorStoreKnowledgeSearchResolver(repository, registry)
    try:
        resolved = resolver.resolve(7, "store-1", timeout_seconds=1)
        assert resolved.retriever is engine
        assert resolved.capabilities.vector
        assert resolved.capabilities.keyword

        with pytest.raises(StoreBindingForbiddenError):
            resolver.resolve(8, "store-1", timeout_seconds=1)
        with pytest.raises(StoreOwnerTenantMissingError):
            resolver.resolve(0, "store-1", timeout_seconds=1)
    finally:
        registry.close()


def test_resolver_maps_store_database_failure_to_retryable_unavailable():
    repository = FakeRepository(error=RuntimeError("db offline"))
    registry = RetrieveEngineRegistry(repository, lambda *_: FakeEngine())
    resolver = VectorStoreKnowledgeSearchResolver(repository, registry)
    try:
        with pytest.raises(StoreBindingUnavailableError):
            resolver.resolve(7, "store-1", timeout_seconds=1)
    finally:
        registry.close()


def test_unbound_resolution_uses_effective_environment_engine_bindings():
    registry = RetrieveEngineRegistry()
    engine = FakeEngine("elasticsearch", ("vector", "keywords"))
    registry.register(engine)
    repository = FakeRepository()
    resolver = VectorStoreKnowledgeSearchResolver(
        repository,
        registry,
        lambda tenant: (
            EngineBinding("elasticsearch", "vector"),
            EngineBinding("elasticsearch", "keywords"),
        )
        if tenant == 7
        else (),
    )
    try:
        resolved = resolver.resolve(7, "", timeout_seconds=1)
        assert resolved.capabilities.vector and resolved.capabilities.keyword
        request = RetrievalRequest("q", ("kb",), 5, 0.2, "keywords")
        outcome = resolved.retriever.retrieve(
            (request,), timeout_seconds=1, cancellation_event=Event()
        )
        assert outcome.error is None
        assert engine.calls[0][0] == (request,)
        empty = resolver.resolve(8, "", timeout_seconds=1)
        assert not empty.capabilities.vector and not empty.capabilities.keyword
        without_environment = VectorStoreKnowledgeSearchResolver(repository, registry)
        with pytest.raises(StoreBindingUnavailableError):
            without_environment.resolve(8, "", timeout_seconds=1)
    finally:
        registry.close()


def test_unregistered_store_is_not_found_and_factory_panic_is_retryable():
    repository = FakeRepository({(7, "store-1"): {"id": "store-1"}})
    registry = RetrieveEngineRegistry(repository, lambda *_: (_ for _ in ()).throw(ValueError("panic")))
    try:
        with pytest.raises(StoreBindingUnavailableError):
            registry.get_or_load_by_store_id(7, "store-1", timeout_seconds=1)
        registry.unregister_by_store_id("store-1")
        missing_registry = RetrieveEngineRegistry()
        try:
            with pytest.raises(StoreBindingNotFoundError):
                missing_registry.get_or_load_by_store_id(7, "store-1", timeout_seconds=1)
        finally:
            missing_registry.close()
    finally:
        registry.close()
