from rag_agentic.application.memory_lexical import LexicalMemoryItem
from rag_agentic.application.memory_retrieval import (
    merge_vector_hits,
    select_hybrid_recall,
)


def test_merge_vector_hits_adds_outside_pool_and_respects_exclusions():
    resident = LexicalMemoryItem("database setup", id="a")
    outside = LexicalMemoryItem("moved database to postgres", id="b")
    ignored = LexicalMemoryItem("other", id="c")

    ranking, pool, added = merge_vector_hits(
        [resident], [outside, resident, ignored, None], {"c"}
    )
    assert ranking == [1, 0]
    assert pool == [resident, outside]
    assert added == 1


def test_hybrid_recall_combines_rankings_and_reports_candidates_outside_lexical_pool():
    lexical = LexicalMemoryItem("database connection", id="lex")
    semantic = LexicalMemoryItem("store runs on PostgreSQL", id="semantic")
    result = select_hybrid_recall(
        "database connection pool configuration",
        [lexical],
        [semantic],
        max_items=3,
        rune_budget=100,
    )
    assert set(result.items) == {lexical, semantic}
    assert result.trace.mode == "hybrid"
    assert result.trace.vector_hits == 1
    assert result.trace.vector_outside_pool == 1
    assert result.trace.fused_candidates == 2
    assert result.trace.matched == 2


def test_hybrid_recall_falls_back_to_lexical_when_vector_search_is_empty():
    item = LexicalMemoryItem("PostgreSQL server", id="a")
    result = select_hybrid_recall(
        "PostgreSQL", [item], [], max_items=2, rune_budget=40,
        vector_skip_reason="embed_failed",
    )
    assert result.items == (item,)
    assert result.trace.mode == "lexical_only"
    assert result.trace.vector_skip_reason == "embed_failed"


def test_hybrid_recall_skips_long_items_without_blocking_shorter_hits():
    long = LexicalMemoryItem("database " + "x" * 40, id="long")
    short = LexicalMemoryItem("database", id="short")
    result = select_hybrid_recall(
        "database", [long, short], [long, short], max_items=2, rune_budget=20
    )
    assert result.items == (short,)
