from rag_agentic.application.chat_neighbor_expansion import (
    ChatNeighborExpander,
    merge_ordered_content,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class ChunkStore:
    def __init__(self, chunks=(), *, fail_ids=False):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.fail_ids = fail_ids
        self.calls = []

    def fetch_chunks_by_ids(self, tenant_id, ids):
        self.calls.append((tenant_id, tuple(ids)))
        if self.fail_ids:
            raise RuntimeError("database unavailable")
        return [self.chunks[identifier] for identifier in ids if identifier in self.chunks]


def chunk(identifier, content, **kwargs):
    return ChunkRecord(
        identifier,
        kwargs.pop("knowledge_id", "doc"),
        content,
        chunk_type="text",
        **kwargs,
    )


def hit(identifier, content, *, chunk_type="text"):
    return SearchHit(
        identifier,
        PassageSource(content, chunk_type=chunk_type),
        0.8,
        knowledge_id="doc",
        chunk_type=chunk_type,
        start_at=10,
        end_at=20,
    )


def test_expands_short_hit_with_same_knowledge_neighbors_and_keeps_coordinates():
    store = ChunkStore(
        [
            chunk("prev", "edited previous body", next_chunk_id="base"),
            chunk(
                "base",
                "edited base body",
                previous_chunk_id="prev",
                next_chunk_id="next",
            ),
            chunk("next", "edited next body", previous_chunk_id="base"),
        ]
    )

    result = ChatNeighborExpander(store).expand(1, [hit("base", "old short body")])[0]

    for expected in ("edited previous body", "edited base body", "edited next body"):
        assert expected in result.passage.content
    assert result.start_at == 10 and result.end_at == 20
    assert result.content_rewritten
    assert result.sub_chunk_ids == ("prev", "next")
    assert store.calls[0] == (1, ("base",))


def test_neighbor_from_another_knowledge_is_not_included():
    store = ChunkStore(
        [
            chunk("base", "base text", next_chunk_id="foreign"),
            chunk("foreign", "foreign text", knowledge_id="other"),
        ]
    )

    result = ChatNeighborExpander(store).expand(2, [hit("base", "base text")])[0]

    assert result.passage.content == "base text"
    assert result.content_rewritten


def test_neighbor_prefetch_failure_retries_during_per_hit_expansion():
    class FlakyNeighborStore(ChunkStore):
        def __init__(self, chunks):
            super().__init__(chunks)
            self.neighbor_attempts = 0

        def fetch_chunks_by_ids(self, tenant_id, ids):
            if tuple(ids) == ("next",):
                self.neighbor_attempts += 1
                if self.neighbor_attempts == 1:
                    raise RuntimeError("temporary read failure")
            return super().fetch_chunks_by_ids(tenant_id, ids)

    base_text = "B" * 250
    next_text = "N" * 120
    store = FlakyNeighborStore(
        [
            chunk("base", base_text, next_chunk_id="next"),
            chunk("next", next_text, previous_chunk_id="base"),
        ]
    )

    expanded = ChatNeighborExpander(store).expand(3, [hit("base", base_text)])[0]

    assert store.neighbor_attempts == 2
    assert expanded.passage.content == base_text + "\n\n" + next_text
    assert expanded.sub_chunk_ids == ("next",)


def test_long_hit_is_never_cut_and_budget_left_by_short_side_goes_to_other():
    base = "base"
    content = merge_ordered_content("short prev", base, "n" * 100, 60)

    assert content.startswith("short prev\n\n" + base + "\n\n")
    assert content.endswith("n" * 46)

    long_hit = "matched " + "x" * 900
    assert merge_ordered_content("p" * 400, long_hit, "n" * 400, 850) == long_hit


def test_lookup_failure_fails_open_and_nontext_hits_skip_storage():
    result = hit("base", "short")
    assert ChatNeighborExpander(ChunkStore(fail_ids=True)).expand(3, [result]) == (result,)

    nontext = hit("faq", "short", chunk_type="faq")
    store = ChunkStore()
    assert ChatNeighborExpander(store).expand(3, [nontext]) == (nontext,)
    assert store.calls == []
