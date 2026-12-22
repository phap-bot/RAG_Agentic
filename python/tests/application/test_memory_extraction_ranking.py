from datetime import datetime, timezone

from rag_agentic.application.memory_extraction import TranscriptLine, TranscriptSegment
from rag_agentic.application.memory_extraction_ranking import MemoryExtractionRanker
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.models.memory import MemoryItem, MemoryScope


class _Repository:
    def __init__(self, hits):
        self.hits = hits
        self.queries = []

    def search_items_by_vector(self, scope, vector, **options):
        self.queries.append((scope, tuple(vector), options))
        return self.hits


class _Embedder:
    def __init__(self, vector):
        self.vector = vector
        self.queries = []

    def embed(self, text, *, cancellation_event=None):
        self.queries.append(text)
        return self.vector


class _ModelService:
    def __init__(self, model):
        self.model = model
        self.requested = []

    def get_embedding_model(self, tenant_id, model_id):
        self.requested.append((tenant_id, model_id))
        return self.model


def _item(item_id, importance):
    return MemoryItem(
        id=item_id,
        tenant_id=1,
        subject_id="alice",
        kind="fact",
        content=item_id,
        importance=importance,
    )


def _segment():
    return TranscriptSegment(
        "chat",
        (
            TranscriptLine(
                "chat",
                "message",
                datetime(2026, 6, 1, tzinfo=timezone.utc),
                "We moved production to PostgreSQL",
            ),
        ),
        (),
        None,
        "message",
    )


def test_ranker_queries_configured_model_and_uses_semantic_hits_outside_top_importance():
    fallback = [_item(f"important-{index}", 5) for index in range(15)]
    semantic_hit = _item("semantic-hit", 1)
    repository = _Repository([semantic_hit])
    embedder = _Embedder((0.1, 0.9))
    service = _ModelService(embedder)
    ranker = MemoryExtractionRanker(repository, service)
    config = MemoryExtractionConfig(
        enabled=True,
        embedding_model_id="memory-embedding",
    )

    ranked = ranker.rank(MemoryScope(1, "alice"), config, _segment(), fallback)

    assert ranked == [semantic_hit]
    assert embedder.queries == ["We moved production to PostgreSQL"]
    assert service.requested == [(1, "memory-embedding")]
    assert repository.queries[0][1] == (0.1, 0.9)
    assert repository.queries[0][2] == {
        "model_id": "memory-embedding",
        "kinds": ("profile", "preference", "fact", "task", "interest"),
        "limit": 15,
        "min_score": 0.5,
    }


def test_ranker_falls_back_when_vector_recall_is_disabled_or_unavailable():
    fallback = [_item(f"important-{index}", 5) for index in range(15)]
    repository = _Repository([])
    service = _ModelService(_Embedder((1.0, 0.0)))
    ranker = MemoryExtractionRanker(repository, service)
    config = MemoryExtractionConfig(
        enabled=True,
        embedding_model_id="memory-embedding",
        vector_recall=False,
    )

    assert ranker.rank(MemoryScope(1, "alice"), config, _segment(), fallback) == fallback
    assert repository.queries == []
    assert service.requested == []

    default_config = MemoryExtractionConfig(
        enabled=True,
        embedding_model_id="memory-embedding",
    )
    assert ranker.rank(
        MemoryScope(1, "alice"), default_config, _segment(), fallback
    ) == fallback
    assert len(repository.queries) == 1
