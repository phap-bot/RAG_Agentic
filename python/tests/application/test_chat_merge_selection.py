from rag_agentic.application.chat_merge_selection import (
    MATCH_TYPE_GRAPH,
    RETRIEVAL_STAGE_MERGE,
    select_chat_merge_inputs,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


def hit(identifier, score, match_type=0):
    return SearchHit(identifier, PassageSource(identifier), score, match_type=match_type)


def test_nonempty_rerank_results_take_precedence_without_a_second_cut():
    reranked = (hit("reranked", 0.2),)
    fallback = (hit("fallback", 0.99),)

    selection = select_chat_merge_inputs(reranked, fallback, rerank_top_k=1)

    assert selection.results == reranked
    assert selection.used_rerank
    assert selection.truncation_candidates is None


def test_fallback_sorts_stably_and_keeps_graph_hits_beyond_top_k():
    results = (
        hit("low", 0.1),
        hit("graph-first", 0.0, match_type=MATCH_TYPE_GRAPH),
        hit("high", 0.9),
        hit("mid", 0.5),
        hit("graph-second", 0.0, match_type=MATCH_TYPE_GRAPH),
    )

    selection = select_chat_merge_inputs((), results, rerank_top_k=2)

    assert [result.id for result in selection.results] == [
        "high",
        "mid",
        "graph-first",
        "graph-second",
    ]
    assert not selection.used_rerank
    assert selection.truncation_candidates == 5
    assert selection.truncation_stage == RETRIEVAL_STAGE_MERGE


def test_fallback_records_no_truncation_if_only_graph_hits_are_outside_top_k():
    results = (hit("ranked", 0.9), hit("graph", 0.0, match_type=MATCH_TYPE_GRAPH))

    selection = select_chat_merge_inputs((), results, rerank_top_k=1)

    assert [result.id for result in selection.results] == ["ranked", "graph"]
    assert selection.truncation_candidates is None
    assert selection.truncation_stage is None


def test_zero_or_negative_top_k_disables_fallback_cut():
    results = (hit("low", 0.1), hit("high", 0.9))

    for top_k in (0, -1):
        selection = select_chat_merge_inputs((), results, rerank_top_k=top_k)

        assert [result.id for result in selection.results] == ["high", "low"]
        assert selection.truncation_candidates is None


def test_equal_scores_keep_original_order_during_fallback_sort():
    results = (hit("first", 0.5), hit("second", 0.5), hit("third", 0.5))

    selection = select_chat_merge_inputs((), results, rerank_top_k=2)

    assert [result.id for result in selection.results] == ["first", "second"]
    assert selection.truncation_candidates == 3

