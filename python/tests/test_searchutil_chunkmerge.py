from dataclasses import dataclass

from rag_agentic.searchutil import (
    append_with_exact_overlap,
    append_with_overlap,
    contains_chunk_content,
    extract_snippet,
    join_chunk_content,
    merge_text_chunks,
)


@dataclass
class Chunk:
    content: str
    start_at: int
    end_at: int
    chunk_index: int


def test_append_with_overlap_uses_text_when_table_header_was_prepended():
    header = "| 列1 | 列2 | 列3 |\n|:---|:---|:---|\n"
    overlap_rows = "| 第5行 | 内容5A | 内容5B |\n| 第6行 | 内容6A | 内容6B |\n"
    acc = header + "| 第1行 | x | — |\n| 第4行 | 内容4A | 内容4B |\n" + overlap_rows
    new_rows = "| 第7行 | 内容7A | 内容7B |\n| 第8行 | 内容8A | 内容8B |\n"
    assert append_with_overlap(acc, header + overlap_rows + new_rows, len(overlap_rows)) == acc + new_rows


def test_append_with_overlap_does_not_trim_contiguous_repeated_content():
    repeated = "The system shall maintain a complete audit trail of all transactions."
    acc = "3.2 Logging Requirements\n\n" + repeated
    next_content = "\n\n5.1 Security Controls\n\n* Role-based access\n* Encryption at rest\n\n5.2 Compliance\n\n" + repeated + " This satisfies SOC 2."
    assert append_with_overlap(acc, next_content, 0) == acc + next_content


def test_append_with_exact_overlap_validates_coordinates_and_text():
    overlap = "shared boundary text"
    assert append_with_exact_overlap("before " + overlap, overlap + " after", len(overlap)) == (
        "before " + overlap + " after",
        True,
    )
    assert append_with_exact_overlap("abcdefghijkl", "XYZdefghijkl", 6) == ("", False)
    assert append_with_exact_overlap("short", "shorter", -1) == ("", False)


def test_join_chunk_content_collapses_containment_and_boundary_overlap():
    outer = "prefix complete current body suffix"
    assert contains_chunk_content(outer, "complete current body")
    assert join_chunk_content(outer, "complete current body", "\n\n") == outer
    overlap = "shared boundary text"
    assert join_chunk_content("before " + overlap, overlap + " after", "\n\n") == (
        "before " + overlap + " after"
    )


def test_merge_text_chunks_orders_stitches_and_separates_gaps():
    header = "| a | b |\n|:--|:--|\n"
    chunks = [
        Chunk(header + "| r2 | y |\n| r3 | z |\n", 10, 40, 1),
        Chunk(header + "| r1 | x |\n| r2 | y |\n", 0, 20, 0),
    ]
    assert merge_text_chunks(chunks, "\n") == header + "| r1 | x |\n| r2 | y |\n| r3 | z |\n"
    assert merge_text_chunks(
        [Chunk("second", 100, 106, 1), Chunk("first", 0, 5, 0)], "\n"
    ) == "first\nsecond"


def test_merge_text_chunks_preserves_repeated_unicode_lines():
    source = "清单：\n" + "- 已核对，无异常。\n" * 30 + "结束。\n"
    spans = ((0, 150), (110, 260), (220, len(source)))
    chunks = [
        Chunk(source[start:end], start, end, index)
        for index, (start, end) in enumerate(spans)
    ]
    assert merge_text_chunks(chunks, "\n") == source


def test_merge_text_chunks_preserves_repeated_rows_and_log_lines():
    logs = "".join(
        f"2026-01-01 WARN slow request id={i}\n"
        if i % 10 == 0
        else "2026-01-01 INFO request handled ok\n"
        for i in range(60)
    )
    cases = (
        (
            "alpha\n" + "repeat line here\n" * 4 + "omega\n",
            ((0, 40), (23, 1 << 20)),
        ),
        (logs, ((0, 490), (420, 910), (840, 1330), (1260, 1750), (1680, 1 << 20))),
    )
    for source, spans in cases:
        chunks = [
            Chunk(source[start : min(end, len(source))], start, min(end, len(source)), i)
            for i, (start, end) in enumerate(spans)
        ]
        assert merge_text_chunks(chunks, "\n") == source


def test_join_chunk_content_handles_unicode_boundary_windows():
    overlap = "界🙂" * 200
    acc = "旧" * 500 + overlap
    next_content = overlap + "新" * 500
    assert join_chunk_content(acc, next_content, "\n") == acc + "新" * 500


def test_extract_snippet_uses_case_insensitive_unicode_codepoint_windows():
    before = "前" * 59 + "🙂"
    after = "🚀" + "后" * 59
    matched = "中" * 99 + "🧪"
    content = "outside" + before + matched + "界" + after + "outside"

    assert extract_snippet(content, "中+🧪界") == f"... {before}{matched}...{after} ..."


def test_extract_snippet_caps_match_and_normalizes_context_whitespace():
    content = "start\n" + ("word " * 30) + "finish"
    snippet = extract_snippet(content, "(word\\s*){20,}")

    assert snippet.startswith("... ")
    assert snippet.endswith(" ...")
    assert "  " not in snippet
    assert "\n" not in snippet
    assert "..." in snippet[4:-4]


def test_extract_snippet_returns_empty_for_invalid_or_empty_queries():
    assert extract_snippet("hello world", "(") == ""
    assert extract_snippet("", "hello") == ""
    assert extract_snippet("hello", "") == ""
