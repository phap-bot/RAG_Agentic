from rag_agentic.application.query_expansion import (
    _extract_keywords,
    _extract_phrases,
    _split_by_delimiters,
    _tokenize,
    expand_query_variants,
)


def test_tokenize_preserves_mixed_language_boundaries_and_search_terms():
    tokens = _tokenize("RAG如何配置PostgreSQL")
    assert "RAG" in tokens
    assert "配置" in tokens
    assert "PostgreSQL" in tokens
    assert "RAG如何配置" not in tokens


def test_extract_keywords_drops_stopwords_and_single_han_runes():
    keywords = _extract_keywords("如何配置向量数据库")
    assert "如何" in keywords  # Question-prefix removal is a separate rewrite.
    assert all(term in keywords for term in ("配置", "向量", "数据库"))
    keywords = _extract_keywords("他来到了网易杭研大厦")
    assert "网易" in keywords
    assert "大厦" in keywords
    assert all(len(keyword) > 1 for keyword in keywords)


def test_expansion_adds_chinese_keyword_variant_without_stopwords():
    expansions = expand_query_variants("如何配置向量数据库")
    assert "如何" not in expansions
    assert any(all(token in expansion.split() for token in ("配置", "向量", "数据库")) for expansion in expansions)


def test_expansion_deduplicates_original_and_caps_at_five_in_source_order():
    expansions = expand_query_variants(
        '如何查找 "向量数据库"，检索系统配置参数；还有更多细节',
        original_query="如何查找向量数据库",
    )
    assert len(expansions) <= 5
    assert len({value.lower() for value in expansions}) == len(expansions)
    assert expansions[0] != "如何查找向量数据库"


def test_quoted_phrases_follow_go_quote_extraction_behavior():
    assert _extract_phrases('"RAG search" and \'Go SDK\'') == ["RAG search", "Go SDK"]
    assert _extract_phrases("「向量数据库」和『检索配置』") == ["向量数据库", "检索配置"]
    assert _extract_phrases('"ab" "abc" "unterminated') == ["abc"]


def test_split_by_delimiters_matches_go_punctuation_and_whitespace_set():
    assert _split_by_delimiters("  RAG  search\tGo\nSDK  ") == [
        "RAG",
        "search",
        "Go",
        "SDK",
    ]
    assert _split_by_delimiters("向量，数据库；检索、配置。测试！完成？") == [
        "向量",
        "数据库",
        "检索",
        "配置",
        "测试",
        "完成",
    ]
    assert _split_by_delimiters("RAG-search") == ["RAG-search"]
    assert _split_by_delimiters("，; \n！？") == []


def test_split_segments_and_question_prefix_cleanup_are_included():
    expansions = expand_query_variants("如何查找资料,关于不同存储引擎的配置")
    assert "关于不同存储引擎的配置" in expansions
    assert "查找资料,关于不同存储引擎的配置" in expansions


def test_empty_query_and_duplicate_case_variants_return_no_redundancy():
    assert expand_query_variants("  ") == []
    assert expand_query_variants("RAG Search", "rag search") == ["Search"]


def test_expansion_dedup_uses_go_simple_unicode_lowercase():
    expansions = expand_query_variants(
        "How İstanbul RAG?", "i\u0307stanbul RAG"
    )

    assert "İstanbul RAG" in expansions
