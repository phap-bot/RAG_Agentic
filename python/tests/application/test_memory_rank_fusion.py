from rag_agentic.application.memory_rank_fusion import fuse_rankings, vector_fanout


def test_reciprocal_rank_fusion_keeps_agreed_items_first_and_all_candidates():
    assert fuse_rankings([3, 1], [1, 2]) == [1, 3, 2]


def test_fusion_preserves_input_order_when_only_one_source_is_available():
    assert fuse_rankings([5, 2], []) == [5, 2]
    assert fuse_rankings([], [5, 2]) == [5, 2]
    assert fuse_rankings([], []) == []


def test_fusion_stably_orders_equal_scores_by_first_seen():
    assert fuse_rankings([4, 8], [8, 4]) == [4, 8]


def test_vector_fanout_uses_floor_and_four_times_result_limit():
    assert vector_fanout(0) == 20
    assert vector_fanout(5) == 20
    assert vector_fanout(8) == 32
