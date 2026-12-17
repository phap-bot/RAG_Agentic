from rag_agentic.source_locations import (
    SourceBlock,
    SourceIndex,
    SourceUnit,
    align_source_blocks,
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


def test_alignment_places_complete_units_in_order_and_keeps_line_markers():
    markdown = (
        "# 公路工程\n\n8.14.11 索夹与吊索施工应符合下列规定：\n\n"
        "1. 在满足施工需要的前提下，应减小猫道面层开孔面积。\n\n"
        "![图](data:image/png;base64,QUJDREVGR0g=)\n\n"
        "| 列 | 值 |\n| --- | --- |\n| 高度 | 12m |\n"
    )
    units = [
        SourceUnit("公路工程", {"type": "docx", "block": 1}),
        SourceUnit("8.14.11 索夹与吊索施工应符合下列规定:", {"type": "docx", "block": 2}),
        SourceUnit("在满足施工需要的前提下,应减小猫道面层开孔面积。", {"type": "docx", "block": 3}),
        SourceUnit("不存在的段落内容不会被放置", {"type": "docx", "block": 4}),
        SourceUnit("列 值", {"type": "docx", "block": 5}),
        SourceUnit("高度 12m", {"type": "docx", "block": 5}),
    ]
    blocks = align_source_blocks(markdown, units)
    assert len(blocks) == 5
    assert blocks[1].start == markdown.index("8.14.11")
    assert blocks[2].start == markdown.index("1. 在满足")
    assert blocks[1].end == blocks[2].start
    assert blocks[-1].locator["block"] == 5
    assert blocks[-1].end == len(markdown)
    assert all(block.locator["mapping"] == "exact" for block in blocks)


def test_alignment_skips_missing_or_displaced_units_without_cascading():
    markdown = "引言内容\n\n第一章正文\n\n第二章标题\n\n第二章正文\n\n图注第一章标题示意图\n"
    units = [
        SourceUnit("引言内容", {"type": "pdf", "page": 1}),
        SourceUnit("第一章标题", {"type": "pdf", "page": 1}),
        SourceUnit("第一章正文", {"type": "pdf", "page": 1}),
        SourceUnit("第二章标题", {"type": "pdf", "page": 2}),
        SourceUnit("第二章正文", {"type": "pdf", "page": 2}),
    ]
    blocks = align_source_blocks(markdown, units)
    assert len(blocks) == 4
    assert [block.locator["page"] for block in blocks] == [1, 1, 2, 2]
    index = SourceIndex.build(markdown, blocks)
    assert index.locators(markdown.index("图注"), len(markdown)) == []

    no_match = align_source_blocks(
        "第一段正确文本。\n第二段实际内容没有匹配。\n第三段正确文本。",
        [
            SourceUnit("第一段正确文本", {"type": "pdf", "page": 1}),
            SourceUnit("第二段OCR错误内容", {"type": "pdf", "page": 2}),
            SourceUnit("第三段正确文本", {"type": "pdf", "page": 3}),
        ],
    )
    assert [block.locator["page"] for block in no_match] == [1, 3]


def test_alignment_requires_unique_complete_matches_and_accounts_for_duplicates():
    duplicate = "目录：设备验收合格。\n正文：设备验收合格。"
    one = [SourceUnit("设备验收合格", {"type": "pdf", "page": 1})]
    assert align_source_blocks(duplicate, one) == []
    repeated_units = [*one, SourceUnit("设备验收合格", {"type": "pdf", "page": 2})]
    repeated = align_source_blocks("设备验收合格\n设备验收合格", repeated_units)
    assert len(repeated) == 2
    assert repeated[1].locator["page"] == 2

    prefix = "共同前缀" * 12
    assert align_source_blocks(
        prefix + "验收不合格",
        [SourceUnit(prefix + "验收合格", {"type": "pdf", "page": 1})],
    ) == []


def test_alignment_preserves_numeric_values_and_decodes_html_entities():
    for markdown, unit in (
        ("数值15毫米", "数值1.5毫米"),
        ("温度5度", "温度-5度"),
        ("比例5", "比例5%"),
        ("值≤5", "值≥5"),
        ("增长为5%", "增长为5"),
        ("115", "15"),
        ("-15", "15"),
    ):
        assert align_source_blocks(
            markdown, [SourceUnit(unit, {"type": "pdf", "page": 1})]
        ) == []

    markdown = "<table><tr><td>限值</td><td>&lt;1.5</td></tr></table>"
    blocks = align_source_blocks(
        markdown,
        [SourceUnit("限值 <1.5", {"type": "pdf", "page": 2})],
    )
    assert len(blocks) == 1
    locator = SourceIndex.build(markdown, blocks).locators(0, len(markdown))[0]
    assert locator["quote"] == "限值 <1.5"
    assert locator.get("partial") is None


def test_alignment_skips_duplicate_or_reordered_units_but_keeps_following_match():
    blocks = align_source_blocks(
        "段落文字\n\n表格内容\n",
        [
            SourceUnit("表格内容", {"type": "pdf", "page": 1}),
            SourceUnit("段落文字", {"type": "pdf", "page": 1}),
        ],
    )
    assert len(blocks) == 1
    assert blocks[0].start == "段落文字\n\n表格内容\n".index("段落文字")


def test_alignment_indexes_thousands_of_unique_rows_without_losing_order():
    row_count = 2000
    lines = ["| id | value |", "| --- | --- |"]
    units = []
    for index in range(row_count):
        value = f"row-{index:04d} value-{index:04d}"
        lines.append(f"| row-{index:04d} | value-{index:04d} |")
        units.append(
            SourceUnit(
                value,
                {
                    "type": "sheet",
                    "sheet": "CSV",
                    "row_start": index + 2,
                    "row_end": index + 2,
                },
            )
        )
    blocks = align_source_blocks("\n".join(lines) + "\n", units)
    assert len(blocks) == row_count
    assert [block.locator["row_start"] for block in blocks] == list(
        range(2, row_count + 2)
    )
