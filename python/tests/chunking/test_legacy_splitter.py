from rag_agentic.chunking import (
    SplitterConfig,
    build_units_with_protection,
    protected_spans,
    split_by_separators,
    split_text,
)


def test_split_text_tracks_unicode_offsets_and_reconstructs_without_overlap():
    text = "你好世界\n\n这是第二段。\n还有一行。\n"
    chunks = split_text(
        text,
        SplitterConfig(
            chunk_size=8,
            chunk_overlap=0,
            separators=("\n\n", "\n", "。"),
        ),
    )
    assert len(chunks) > 1
    assert "".join(chunk.content for chunk in chunks) == text
    assert all(text[chunk.start : chunk.end] == chunk.content for chunk in chunks)
    assert all(chunk.end - chunk.start == len(chunk.content) for chunk in chunks)
    assert [chunk.seq for chunk in chunks] == list(range(len(chunks)))


def test_recursive_separator_priority_bounds_long_paragraphs():
    text = "short lead\n\n" + "This is one fairly short line of text.\n" * 40
    chunks = split_text(
        text,
        SplitterConfig(
            chunk_size=160,
            chunk_overlap=0,
            separators=("\n\n", "\n", ". "),
        ),
    )
    assert len(chunks) > 1
    assert max(len(chunk.content) for chunk in chunks) <= 160
    assert "".join(chunk.content for chunk in chunks) == text


def test_protected_links_images_inline_code_and_math_stay_atomic():
    text = "前言\n![说明](https://example.com/a.png)\n`inline.code`\n$$x. y$$\n结尾"
    spans = protected_spans(text)
    assert len(spans) >= 3
    units = build_units_with_protection(text, spans, ("\n", ". "), 8)
    for token in ("![说明](https://example.com/a.png)", "`inline.code`", "$$x. y$$"):
        assert any(token in unit.text for unit in units)


def test_malformed_cross_line_markdown_link_does_not_protect_whole_document():
    text = "[公章】\n\n" + "这是用于测试切分的中文内容。\n\n" * 40 + "[引用](来源)"
    spans = protected_spans(text)
    assert all("\n" not in text[start:end] for start, end in spans)
    chunks = split_text(
        text,
        SplitterConfig(chunk_size=100, chunk_overlap=0, separators=("\n\n", "\n")),
    )
    assert len(chunks) > 1
    assert max(len(chunk.content) for chunk in chunks) <= 200


def test_semantic_overlap_respects_source_offsets():
    first = "甲" * 15 + "。尾巴"
    text = first + "\n\n" + "后续内容"
    chunks = split_text(
        text,
        SplitterConfig(
            chunk_size=20,
            chunk_overlap=10,
            separators=("\n\n", "\n", "。"),
        ),
    )
    assert len(chunks) == 2
    assert chunks[1].content.startswith("尾巴\n\n")
    assert chunks[1].end - chunks[1].start == len(chunks[1].content)
    assert text[chunks[1].start : chunks[1].end] == chunks[1].content


def test_large_table_repeats_header_as_zero_width_context():
    table_header = "| Name | Age | City |\n| --- | --- | --- |\n"
    rows = "".join(f"| Person {i} | {20 + i} | City {i} |\n" for i in range(12))
    text = "Before the table.\n\n" + table_header + rows + "\nAfter the table."
    chunks = split_text(
        text,
        SplitterConfig(chunk_size=70, chunk_overlap=5, separators=("\n\n", "\n")),
    )
    assert len(chunks) >= 3
    later_rows = [chunk for chunk in chunks if "| Person 4 |" in chunk.content or "| Person 8 |" in chunk.content]
    assert later_rows
    assert all(chunk.content.startswith(table_header) for chunk in later_rows)
    assert all(chunk.end - chunk.start < len(chunk.content) for chunk in later_rows)
    assert all(chunk.start <= chunk.end <= len(text) for chunk in chunks)


def test_token_budget_limits_every_chunk_and_embedding_input():
    text = "没有分隔符的连续中文内容用于验证预算。" * 20
    config = SplitterConfig(
        chunk_size=1000,
        chunk_overlap=0,
        separators=("\n\n", "\n"),
        token_limit=20,
        languages=("zh",),
    )
    chunks = split_text(text, config)
    assert len(chunks) > 1
    assert all(len(chunk.content) <= 30 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == text


def test_recursive_split_retains_delimiters_and_empty_input_is_empty():
    assert split_by_separators("a\nb\n", ("\n",), 1) == ["a", "\n", "b", "\n"]
    assert split_text("", SplitterConfig()) == []
