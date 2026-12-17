from rag_agentic.application.chat_merge_orchestration import ChatMergeOrchestrator
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class ChunkStore:
    def __init__(self, chunks=()):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.calls = []

    def fetch_chunks_by_ids(self, tenant_id, ids):
        self.calls.append(("ids", tenant_id, tuple(ids)))
        return [self.chunks[identifier] for identifier in ids if identifier in self.chunks]

    def fetch_chunks_by_parent_ids(self, tenant_id, parent_ids):
        self.calls.append(("children", tenant_id, tuple(parent_ids)))
        return [chunk for chunk in self.chunks.values() if chunk.parent_chunk_id in parent_ids]


def chunk(identifier, content, **kwargs):
    return ChunkRecord(identifier, "doc", content, knowledge_base_id="kb", **kwargs)


def hit(identifier, content, *, index=0, score=0.5, chunk_type="text", match_type=0):
    return SearchHit(
        identifier,
        PassageSource(content, knowledge_title="Guide", chunk_type=chunk_type),
        score,
        match_type=match_type,
        knowledge_id="doc",
        knowledge_base_id="kb",
        knowledge_title="Guide",
        chunk_type=chunk_type,
        chunk_index=index,
    )


def test_orchestrator_runs_merge_and_attaches_citeable_chunk_sources():
    store = ChunkStore(
        [
            chunk("first", "first body", chunk_index=1, next_chunk_id="second"),
            chunk("second", "second body", chunk_index=2, previous_chunk_id="first"),
        ]
    )
    first = hit("first", "retrieved first", index=1)
    second = hit("second", "retrieved second", index=2)

    result = ChatMergeOrchestrator(store).merge(7, (first, second))

    assert len(result.references) == 1
    reference = result.references[0]
    assert reference.content == "first body\n\nsecond body"
    assert reference.sub_chunk_ids == ("second",)
    assert reference.content_rewritten
    assert [source.id for source in reference.citation_sources] == ["first", "second"]
    assert result.truncation_candidates is None


def test_fallback_top_k_keeps_graph_hits_and_reports_actual_cut_size():
    store = ChunkStore()
    search = (
        hit("top", "a" * 400, score=0.9),
        hit("dropped", "b" * 400, score=0.8),
        hit("graph", "graph evidence", score=0.0, match_type=6),
    )

    result = ChatMergeOrchestrator(store).merge(4, search, rerank_top_k=1)

    assert {reference.id for reference in result.references} == {"top", "graph"}
    assert result.truncation_candidates == 3


def test_rerank_results_take_precedence_and_non_retrieval_short_circuits():
    store = ChunkStore()
    selected = hit("reranked", "ranked content")
    ignored = hit("search", "search content")
    result = ChatMergeOrchestrator(store).merge(2, [ignored], [selected])
    assert [reference.id for reference in result.references] == ["reranked"]

    calls_before_skip = list(store.calls)
    skipped = ChatMergeOrchestrator(store).merge(2, [ignored], retrieval_needed=False)
    assert skipped.references == ()
    assert store.calls == calls_before_skip
