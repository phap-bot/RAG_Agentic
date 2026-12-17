from rag_agentic.chunking import (
    LANG_CHINESE,
    LANG_ENGLISH,
    LANG_GERMAN,
    LANG_MIXED,
    Chunk,
    SplitUnit,
    TokenBudgetConfig,
    approx_token_count,
    approx_token_count_from_rune_len,
    chars_for_token_limit,
    detect_language,
    enforce_chunk_budget,
    split_oversize_units,
    token_budget_language,
    token_rune_budget,
)


def test_token_estimates_and_character_budget_match_go_ratios():
    assert approx_token_count("The quick brown fox jumps over the lazy dog.", LANG_ENGLISH) == 11
    assert approx_token_count("这是一段中文测试内容用于检验分词估算", LANG_CHINESE) == 11
    assert approx_token_count("", LANG_ENGLISH) == 0
    assert approx_token_count_from_rune_len(0, LANG_ENGLISH) == 0
    assert approx_token_count("Hello world hello world", "unknown") == 8
    assert chars_for_token_limit(1000, LANG_ENGLISH) == 3600
    assert chars_for_token_limit(0, LANG_ENGLISH) == 0


def test_language_detection_matches_supported_script_and_german_heuristics():
    assert detect_language("") == LANG_MIXED
    assert detect_language("The quick brown fox jumps over the lazy dog.") == LANG_ENGLISH
    assert detect_language("Der schnelle braune Fuchs springt über den faulen Hund.") == LANG_GERMAN
    assert detect_language("Das ist ein Test und nicht mit Umlauten.") == LANG_GERMAN
    assert detect_language("这是一段中文测试内容") == LANG_CHINESE
    assert detect_language("This 这是 mixed 测试 content with 多语言 inside") == LANG_MIXED


def test_token_budget_uses_configured_language_not_detected_document_language():
    config = TokenBudgetConfig(token_limit=100, languages=(LANG_CHINESE, LANG_ENGLISH))
    assert token_budget_language(config) == LANG_CHINESE
    assert token_rune_budget(config) == chars_for_token_limit(100, LANG_CHINESE)
    assert token_rune_budget(TokenBudgetConfig(token_limit=0)) == 0


def test_oversize_units_split_at_nearby_whitespace_without_losing_source_offsets():
    text = "一二三四五六七八九十\nabcdefghij klmnopqrst\nuvwxyz"
    units = split_oversize_units([SplitUnit(text, 100, 100 + len(text))], 13)
    assert len(units) > 1
    assert "".join(unit.text for unit in units) == text
    assert units[0].start == 100
    assert units[-1].end == 100 + len(text)
    assert all(unit.end - unit.start == len(unit.text) for unit in units)
    assert all(left.end == right.start for left, right in zip(units, units[1:]))


def test_enforce_budget_caps_body_and_embedding_content_and_preserves_source_spans():
    body = "第一段内容没有空格\n第二段内容也没有空格\n第三段内容持续增长"
    budget = 12
    chunks = enforce_chunk_budget(
        [Chunk(content=body, context_header="章节 " + "标题" * 12, start=0, end=len(body))],
        budget,
    )
    assert len(chunks) > 1
    assert all(len(chunk.content) <= budget for chunk in chunks)
    assert all(len(chunk.embedding_content()) <= budget for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == body
    assert all(chunk.seq == index for index, chunk in enumerate(chunks))
    assert all(
        body[chunk.start : chunk.end] == chunk.content[-(chunk.end - chunk.start) :]
        for chunk in chunks
    )


def test_enforce_budget_drops_synthetic_prefix_before_source_text():
    prefix = "| very long synthetic header |\n"
    body = "source text that must remain indexed"
    content = prefix + body
    chunk = Chunk(content=content, start=0, end=len(body))
    result = enforce_chunk_budget([chunk], 8)
    assert "".join(item.content for item in result) == body
    assert all(item.end - item.start == len(item.content) for item in result)
    assert all(body[item.start : item.end] == item.content for item in result)


def test_embedding_content_trims_body_but_keeps_context_header():
    chunk = Chunk(content="  body text \n", context_header="A > B")
    assert chunk.embedding_content() == "A > B\n\nbody text"
