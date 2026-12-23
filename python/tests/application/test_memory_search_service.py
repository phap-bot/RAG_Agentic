from datetime import datetime, timezone
from threading import Event

from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_search_service import MemorySearchApplicationService
from rag_agentic.models.memory import MemoryItem, MemoryScope, MemorySettings, MemorySubject


class Repository:
    def __init__(self, candidates=(), vector_hits=(), *, error=None, subject=None):
        self.candidates = list(candidates)
        self.vector_hits = list(vector_hits)
        self.error = error
        self.subject = subject or MemorySubject(
            id="subject-row", tenant_id=3, subject_id="user-7"
        )
        self.calls = []
        self.touched = Event()
        self.touched_ids = ()

    def get_subject(self, scope):
        self.calls.append(("subject", scope))
        return self.subject

    def list_active_by_kinds(self, scope, kinds, limit):
        self.calls.append(("candidates", scope, tuple(kinds), limit))
        if self.error:
            raise self.error
        return self.candidates[:limit]

    def search_items_by_vector(self, scope, vector, **kwargs):
        self.calls.append(("vector", scope, tuple(vector), kwargs))
        return self.vector_hits[: kwargs["limit"]]

    def touch_used(self, scope, item_ids):
        self.touched_ids = tuple(item_ids)
        self.touched.set()


class Settings:
    def __init__(self, effective=True):
        self.effective = effective

    def get_settings(self, scope):
        return MemorySettings(workspace_enabled=self.effective, effective=self.effective)


class EmbeddingModel:
    def embed(self, text, *, cancellation_event=None):
        return [1.0, 0.0]


class Models:
    def get_embedding_model(self, tenant_id, model_id):
        return EmbeddingModel()


def _item(item_id, content, *, topic="", valid_from=None):
    return MemoryItem(
        id=item_id,
        tenant_id=3,
        subject_id="user-7",
        kind="fact",
        content=content,
        topic=topic,
        valid_from=valid_from or datetime(2025, 1, 1, tzinfo=timezone.utc),
    )


def _service(repository, *, effective=True, config=None, model_service=None):
    return MemorySearchApplicationService(
        repository,
        Settings(effective),
        lambda tenant_id: config,
        model_service,
    )


def test_memory_search_uses_request_scope_and_touches_returned_items():
    item = _item("m-1", "Uses PostgreSQL for the main database", topic="Database")
    repository = Repository([item])
    service = _service(repository)
    scope = MemoryScope(3, "user-7")

    result = service.bind(scope).search_memory("PostgreSQL database", 10)

    assert result.available and [row.id for row in result.items] == ["m-1"]
    assert repository.calls[1][1].tenant_id == 3
    assert repository.calls[1][1].subject_id == "user-7"
    assert repository.touched.wait(1)
    assert repository.touched_ids == ("m-1",)


def test_memory_search_keeps_disabled_and_agent_disabled_distinct_from_empty():
    scope = MemoryScope(3, "user-7")
    repo = Repository([_item("m-1", "PostgreSQL")])

    workspace_off = _service(repo, effective=False).bind(scope).search_memory("database", 10)
    agent_off = _service(repo).bind(scope, agent_memory_allowed=False).search_memory("database", 10)
    no_match = _service(Repository([_item("m-1", "PostgreSQL")])).bind(scope).search_memory("sports", 10)

    assert not workspace_off.available
    assert not agent_off.available
    assert no_match.available and no_match.items == ()


def test_memory_search_uses_semantic_hits_outside_lexical_pool_and_rune_budget():
    candidate = _item("lexical", "Database hosting runs on PostgreSQL")
    vector_hit = _item("semantic", "Uses relational storage", topic="Database")
    repository = Repository([candidate], [vector_hit])
    config = MemoryExtractionConfig(enabled=True, vector_recall=True, embedding_model_id="embed-1")
    service = _service(repository, config=config, model_service=Models())

    result = service.bind(MemoryScope(3, "user-7")).search_memory("database", 10)

    assert result.available
    assert "semantic" in [item.id for item in result.items]
    vector_call = next(call for call in repository.calls if call[0] == "vector")
    assert vector_call[3]["limit"] == 40
    assert vector_call[3]["min_score"] == 0.5


def test_memory_search_reports_active_read_failure_but_degrades_vector_failure_to_lexical():
    scope = MemoryScope(3, "user-7")
    broken_repo = Repository(error=RuntimeError("database offline"))
    read_failed = _service(broken_repo).bind(scope).search_memory("database", 10)

    class BrokenModel:
        def get_embedding_model(self, tenant_id, model_id):
            raise RuntimeError("embedding offline")

    item = _item("m-1", "Database runs on PostgreSQL")
    fallback_repo = Repository([item])
    config = MemoryExtractionConfig(enabled=True, embedding_model_id="embed-1")
    fallback = _service(fallback_repo, config=config, model_service=BrokenModel()).bind(scope).search_memory("database", 10)

    assert read_failed.available and read_failed.read_failed
    assert fallback.available and [row.id for row in fallback.items] == ["m-1"]


def test_memory_search_requires_scope_and_clamps_limit_before_vector_fanout():
    try:
        _service(Repository()).bind(MemoryScope(0, "user-7"))
    except ValueError as exc:
        assert "authenticated tenant and subject" in str(exc)
    else:
        raise AssertionError("invalid scope should be rejected")

    repository = Repository()
    config = MemoryExtractionConfig(enabled=True, embedding_model_id="embed-1")
    _service(repository, config=config, model_service=Models()).bind(
        MemoryScope(3, "user-7")
    ).search_memory("database", 1000)
    vector_call = next(call for call in repository.calls if call[0] == "vector")
    assert vector_call[3]["limit"] == 80
