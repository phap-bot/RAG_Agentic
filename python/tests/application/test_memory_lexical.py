from datetime import datetime, timezone

from rag_agentic.application.memory_lexical import (
    LexicalMemoryItem,
    lexical_ranking,
    select_recall_items,
    select_resident_interests,
    tokenize_memory_text,
)


def test_tokenizer_splits_han_and_keeps_unicode_alphanumeric_runs():
    assert tokenize_memory_text("PostgreSQL 数据库 v2.0") == (
        "postgresql",
        "数",
        "据",
        "库",
        "v2",
        "0",
    )


def test_ranking_uses_topic_and_content_but_ignores_one_character_latin_query():
    items = [
        LexicalMemoryItem("moved to PostgreSQL", topic="database", importance=3),
        LexicalMemoryItem("likes tea", topic="database migrations", importance=3),
        LexicalMemoryItem("unrelated preference", importance=5),
    ]
    assert lexical_ranking("PostgreSQL", items) == [0]
    assert lexical_ranking("x", items) == []
    assert lexical_ranking("database migrations", items) == [1, 0]


def test_equal_score_prefers_newer_item_and_budget_skips_long_item():
    older = LexicalMemoryItem(
        "database older", importance=3, valid_from=datetime(2024, 1, 1, tzinfo=timezone.utc)
    )
    newer = LexicalMemoryItem(
        "database new", importance=3, valid_from=datetime(2025, 1, 1, tzinfo=timezone.utc)
    )
    long = LexicalMemoryItem("database " + "x" * 30, importance=3)
    short = LexicalMemoryItem("database", importance=3)
    assert lexical_ranking("database", [older, newer]) == [1, 0]
    assert select_recall_items("database", [long, short], max_items=2, rune_budget=20) == [short]


def test_topic_and_content_features_do_not_join_across_field_boundary():
    item = LexicalMemoryItem(content="接池", topic="连")
    # No whole-word or adjacent-pair feature is synthesized across the fields.
    assert lexical_ranking("连接配置", [item]) == []


def test_resident_interests_prioritize_relevant_then_fill_in_store_order():
    first = LexicalMemoryItem("likes databases", topic="database")
    second = LexicalMemoryItem("likes hiking", topic="outdoors")
    relevant_later = LexicalMemoryItem("maintains PostgreSQL", topic="database")

    selected, relevant = select_resident_interests(
        "PostgreSQL database", [first, second, relevant_later], max_items=2
    )
    assert selected == [relevant_later, first]
    assert relevant == [relevant_later, first]

    selected, relevant = select_resident_interests(
        "unmatched query", [first, second, relevant_later], max_items=2
    )
    assert selected == [first, second]
    assert relevant == []
