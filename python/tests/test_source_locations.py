from rag_agentic.source_locations import (
    SourceBlock,
    SourceIndex,
    append_locator,
    clean_quote,
    merge_locators,
    text_blocks,
)


def test_index_quotes_overlapping_ranges_and_folds_adjacent_same_page():
    text = "第一页正文。\n\n第二页正文开始\n\n第二页正文继续\n\n第三页"
    second_start = text.index("第二页正文开始")
    second_end = text.index("第二页正文继续")
    third_start = text.index("第三页")
    index = SourceIndex.build(
        text,
        [
            SourceBlock(0, second_start, {"type": "pdf", "page": 1}),
            SourceBlock(second_start, second_end, {"type": "pdf", "page": 2}),
            SourceBlock(second_end, third_start, {"type": "pdf", "page": 2}),
            SourceBlock(third_start, len(text), {"type": "pdf", "page": 3, "bbox": [0.1, 0.1, 0.9, 0.2]}),
        ],
    )
    locators = index.locators(second_start + 2, len(text))
    assert len(locators) == 2
    assert locators[0]["page"] == 2
    assert locators[0]["quote"] == "页正文开始 第二页正文继续"
    assert locators[1]["page"] == 3
    assert locators[1]["bbox"] == [0.1, 0.1, 0.9, 0.2]
    assert index.locators(5, 5) == []


def test_unmapped_visible_text_marks_all_returned_locators_partial():
    text = "Matched source text.\nUnmapped conclusion."
    match_end = len("Matched source text.")
    index = SourceIndex.build(
        text,
        [SourceBlock(0, match_end, {"type": "pdf", "page": 1})],
    )
    assert index.locators(0, match_end)[0].get("partial") is None
    all_locators = index.locators(0, len(text))
    assert len(all_locators) == 1
    assert all_locators[0]["partial"] is True


def test_locator_at_returns_copy_without_quote_and_source_index_handles_unsorted_blocks():
    text = "alpha beta gamma"
    index = SourceIndex.build(
        text,
        [
            SourceBlock(6, len(text), {"type": "text", "start": 6, "end": len(text), "quote": "stale"}),
            SourceBlock(0, 5, {"type": "text", "start": 0, "end": 5}),
        ],
    )
    assert index.locators_at(2) == [{"type": "text", "start": 0, "end": 5}]
    assert index.locators_at(8) == [{"type": "text", "start": 6, "end": len(text)}]
    assert index.locators_at(-1) == []


def test_append_locator_folds_consecutive_sheet_rows_but_keeps_gaps():
    locators = []
    append_locator(locators, {"type": "sheet", "sheet": "S1", "row_start": 3, "row_end": 3, "quote": "a"})
    append_locator(locators, {"type": "sheet", "sheet": "S1", "row_start": 4, "row_end": 4, "quote": "b"})
    append_locator(locators, {"type": "sheet", "sheet": "S1", "row_start": 9, "row_end": 9, "quote": "c"})
    assert len(locators) == 2
    assert (locators[0]["row_start"], locators[0]["row_end"]) == (3, 4)
    assert locators[0]["quote"] == "a b"


def test_append_locator_does_not_fold_across_source_revisions_or_regions():
    original = {"type": "pdf", "page": 2, "mapping": "exact", "source_hash": "old", "quote": "first"}
    changed = {**original, "source_hash": "new", "quote": "second"}
    regions = {**original, "bbox": [0, 0, 1, 1], "quote": "region"}
    locators = [dict(original)]
    append_locator(locators, changed)
    append_locator(locators, regions)
    assert len(locators) == 3


def test_merge_deduplicates_exact_entries_but_preserves_distinct_quotes():
    first = {"type": "slide", "slide": 1, "quote": "first"}
    second = {"type": "slide", "slide": 2, "quote": "second"}
    changed_quote = {**first, "quote": "another excerpt"}
    merged = merge_locators([first], [first, second, changed_quote])
    assert merged == [first, second, changed_quote]
    assert merged[0] is not first


def test_clean_quote_strips_markdown_destinations_html_and_caps_codepoints():
    assert clean_quote("见 ![图](https://x/y) 和 [链接](https://example.com) <b>加粗</b> &amp;") == "见 和 链接 加粗 &"
    assert clean_quote("界" * 305) == "界" * 300


def test_empty_source_blocks_have_no_index():
    assert SourceIndex.build("text", []) is None


def test_plain_text_blocks_preserve_paragraph_rune_ranges():
    text = "# Title\n\nFirst line\ncontinued\n\n\nSecond paragraph"
    blocks = text_blocks(text)
    assert len(blocks) == 3
    assert text[blocks[0].start : blocks[0].end] == "# Title\n"
    assert text[blocks[1].start : blocks[1].end] == "First line\ncontinued\n"
    assert text[blocks[2].start : blocks[2].end] == "Second paragraph"
    assert blocks[1].locator == {
        "type": "text",
        "mapping": "exact",
        "start": blocks[1].start,
        "end": blocks[1].end,
    }
