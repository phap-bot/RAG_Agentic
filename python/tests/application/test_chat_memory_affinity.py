import math

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_memory_affinity import (
    AFFINITY_MAX_BOOST,
    AFFINITY_MAX_LOOKUP,
    ChatMemoryAffinityPlugin,
    affinity_factor,
)
from rag_agentic.application.chat_pipeline import PluginError
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class MemoryService:
    def __init__(self, values=None, error=None):
        self.values = values or {}
        self.error = error
        self.calls = []

    def document_affinity(self, knowledge_ids):
        self.calls.append(knowledge_ids)
        if self.error:
            raise self.error
        return self.values


def hit(identifier, knowledge_id, score):
    return SearchHit(identifier, PassageSource(identifier), score, knowledge_id=knowledge_id)


def test_affinity_boosts_only_familiar_documents_and_stable_resorts():
    service = MemoryService({"familiar": 8, "newer": 1})
    chat = ChatManage(
        rerank_result=[hit("familiar-hit", "familiar", 0.65), hit("other-hit", "newer", 0.7)]
    )
    next_called = []
    result = ChatMemoryAffinityPlugin(None, service).on_event(
        None, "chunk_rerank", chat, lambda: next_called.append(True)
    )
    assert result is None
    assert [row.id for row in chat.rerank_result] == ["familiar-hit", "other-hit"]
    assert chat.rerank_result[0].score == 0.65 * AFFINITY_MAX_BOOST
    assert chat.rerank_result[1].score == 0.7
    assert service.calls == [["familiar", "newer"]]
    assert next_called == [True]


def test_boost_curve_starts_at_two_and_saturates_at_eight():
    assert affinity_factor(1) == 1
    assert math.isclose(affinity_factor(8), AFFINITY_MAX_BOOST)
    assert affinity_factor(80) == AFFINITY_MAX_BOOST


def test_lookup_is_unique_and_bounded():
    ids = [f"doc-{i}" for i in range(AFFINITY_MAX_LOOKUP + 10)]
    chat = ChatManage(rerank_result=[hit(str(i), doc_id, 0.5) for i, doc_id in enumerate(ids)])
    service = MemoryService()
    ChatMemoryAffinityPlugin(None, service).on_event(None, "chunk_rerank", chat, lambda: None)
    assert len(service.calls[0]) == AFFINITY_MAX_LOOKUP


def test_errors_and_downstream_errors_do_not_change_results():
    original = [hit("a", "doc", 0.8)]
    chat = ChatManage(rerank_result=list(original))
    error = PluginError("downstream", "failed")
    assert ChatMemoryAffinityPlugin(None, MemoryService({"doc": 8})).on_event(
        None, "chunk_rerank", chat, lambda: error
    ) is error
    assert chat.rerank_result == original

    chat = ChatManage(rerank_result=list(original))
    assert ChatMemoryAffinityPlugin(None, MemoryService(error=OSError("offline"))).on_event(
        None, "chunk_rerank", chat, lambda: None
    ) is None
    assert chat.rerank_result == original
