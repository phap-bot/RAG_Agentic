import pytest

from rag_agentic.application.knowledge_search import (
    DEFAULT_RETRIEVAL_TOP_K,
    MAX_RETRIEVAL_POOL_SIZE,
    MAX_REQUESTED_RESULTS,
    KnowledgeSearchOptions,
    RetrievalConfig,
    RerankOptions,
    SearchParams,
    SearchPipelineSettings,
    apply_knowledge_search_overrides,
    effective_rerank_threshold,
    initial_retrieval_depth,
    normalized_match_count,
    pick_primary_knowledge_base,
)


@pytest.mark.parametrize(
    "requested, expected",
    [
        (0, DEFAULT_RETRIEVAL_TOP_K),
        (-1, DEFAULT_RETRIEVAL_TOP_K),
        (3, 3),
        (MAX_RETRIEVAL_POOL_SIZE, MAX_RETRIEVAL_POOL_SIZE),
        (MAX_RETRIEVAL_POOL_SIZE + 100, MAX_RETRIEVAL_POOL_SIZE),
        (10**100, MAX_RETRIEVAL_POOL_SIZE),
    ],
)
def test_normalized_match_count_is_positive_and_bounded(requested, expected):
    assert normalized_match_count(requested) == expected


@pytest.mark.parametrize(
    "match_count, knowledge_base_count, expected",
    [
        (0, 1, 50),
        (1, 1, 50),
        (10, 1, 50),
        (11, 1, 55),
        (50, 2, 500),
        (200, 8, 500),
        (20, 0, 0),
    ],
)
def test_initial_retrieval_depth_matches_go_overfetch_rule(
    match_count, knowledge_base_count, expected
):
    assert initial_retrieval_depth(match_count, knowledge_base_count) == expected


def test_search_params_normalizes_on_a_value_copy():
    raw = SearchParams(match_count=-5, knowledge_ids=("doc-1",))

    normalized = raw.with_normalized_match_count()

    assert normalized.match_count == DEFAULT_RETRIEVAL_TOP_K
    assert normalized.knowledge_ids == ("doc-1",)
    assert raw.match_count == -5


def test_rerank_options_default_to_enabled_and_enforce_request_limit():
    assert RerankOptions().is_enabled()
    assert RerankOptions(enabled=True).is_enabled()
    assert not RerankOptions(enabled=False).is_enabled()
    RerankOptions(top_k=MAX_REQUESTED_RESULTS).validate()

    with pytest.raises(ValueError, match="must not be negative"):
        RerankOptions(top_k=-1).validate()
    with pytest.raises(ValueError, match=f"must not exceed {MAX_REQUESTED_RESULTS}"):
        RerankOptions(top_k=MAX_REQUESTED_RESULTS + 1).validate()


def test_retrieval_config_effective_defaults_match_go():
    config = RetrievalConfig()

    assert config.effective_embedding_top_k() == 50
    assert config.effective_vector_threshold() == 0.15
    assert config.effective_keyword_threshold() == 0.3
    assert config.effective_rerank_top_k() == 10
    assert config.effective_rerank_threshold() == 0.0
    assert config.effective_rrf_k() == 60
    assert config.effective_rrf_weights() == (0.7, 0.3)
    assert RetrievalConfig(rrf_vector_weight=0.6).effective_rrf_weights() == (0.6, 0.3)


def test_retrieval_config_preserves_explicit_zero_rerank_threshold():
    config = RetrievalConfig(
        embedding_top_k=17,
        vector_threshold=0.0,
        keyword_threshold=0.0,
        rerank_top_k=9,
        rerank_threshold=0.0,
        rrf_k=24,
        rrf_vector_weight=0.5,
        rrf_keyword_weight=0.5,
    )

    assert config.effective_embedding_top_k() == 17
    assert config.effective_vector_threshold() == 0.15
    assert config.effective_keyword_threshold() == 0.3
    assert config.effective_rerank_top_k() == 9
    assert config.effective_rerank_threshold() == 0.0
    assert config.effective_rrf_k() == 24
    assert config.effective_rrf_weights() == (0.5, 0.5)
    assert effective_rerank_threshold(config) == 0.0


def test_missing_retrieval_config_uses_go_rerank_threshold_default():
    assert effective_rerank_threshold(None) == 0.2


def test_search_overrides_keep_tenant_values_when_request_omits_fields():
    base = SearchPipelineSettings(
        embedding_top_k=50,
        vector_threshold=0.15,
        keyword_threshold=0.3,
        rerank_top_k=10,
        rerank_threshold=0.2,
        parent_slot_aggregation=True,
    )

    got = apply_knowledge_search_overrides(base, KnowledgeSearchOptions())

    assert got == SearchPipelineSettings(
        embedding_top_k=50,
        vector_threshold=0.15,
        keyword_threshold=0.3,
        rerank_top_k=10,
        rerank_threshold=0.2,
        parent_slot_aggregation=False,
    )
    assert base.parent_slot_aggregation is True


def test_search_overrides_honor_zero_thresholds_and_expand_embedding_recall():
    base = SearchPipelineSettings(
        embedding_top_k=10,
        vector_threshold=0.15,
        keyword_threshold=0.3,
        rerank_top_k=5,
        rerank_threshold=0.2,
    )
    got = apply_knowledge_search_overrides(
        base,
        KnowledgeSearchOptions(
            vector_threshold=0.0,
            keyword_threshold=0.0,
            match_count=80,
            parent_slot_aggregation=True,
        ),
    )

    assert got.vector_threshold == 0.0
    assert got.keyword_threshold == 0.0
    assert got.rerank_top_k == 80
    assert got.embedding_top_k == 80
    assert got.parent_slot_aggregation is True


def test_search_rerank_override_wins_for_top_k_and_keeps_negative_threshold():
    base = SearchPipelineSettings(
        embedding_top_k=50,
        rerank_top_k=10,
        rerank_threshold=0.2,
    )
    got = apply_knowledge_search_overrides(
        base,
        KnowledgeSearchOptions(
            match_count=20,
            rerank=RerankOptions(top_k=5, threshold=-1.5),
        ),
    )

    assert got.rerank_top_k == 5
    assert got.rerank_threshold == -1.5
    assert got.embedding_top_k == 50


def test_primary_knowledge_base_does_not_silently_pivot():
    bases = [{"id": "kb-1"}, {"id": "kb-2"}]

    assert pick_primary_knowledge_base(bases, "kb-2", id_of=lambda kb: kb["id"]) == bases[1]
    assert pick_primary_knowledge_base(bases, "missing", id_of=lambda kb: kb["id"]) is None
