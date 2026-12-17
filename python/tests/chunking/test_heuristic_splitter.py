from rag_agentic.chunking import (
    SplitterConfig,
    apply_overlap_aligned,
    drop_bounds_inside_spans,
    find_heuristic_boundaries,
    split_by_heuristics,
    split_with_diagnostics,
)
from rag_agentic.chunking.heuristic_splitter import Boundary


def test_form_feed_and_numbered_sections_create_source_backed_chunks():
    body = "Body sentence with enough content to group. " * 8
    text = "1. Introduction\n" + body + "\f2. Methods\n" + body + "3. Results\n" + body
    chunks = split_by_heuristics(
        text,
        SplitterConfig(chunk_size=200, chunk_overlap=20, separators=(". ",)),
    )
    assert len(chunks) >= 2
    assert any("\f2. Methods" in chunk.content for chunk in chunks)
    for chunk in chunks:
        assert chunk.end - chunk.start == len(chunk.content)
        assert text[chunk.start : chunk.end] == chunk.content


def test_chapter_markers_follow_language_hints_and_blank_offsets_are_unicode_safe():
    text = "前言😀\n\n\n第一章 引言\n内容。\n\n\n第二章 方法\n更多内容。"
    all_boundaries = find_heuristic_boundaries(text)
    chinese_boundaries = find_heuristic_boundaries(text, ("zh",))
    assert all(b.rune_start >= 0 for b in all_boundaries)
    assert chinese_boundaries
    assert any(text[b.rune_start :].startswith("第一章") for b in chinese_boundaries)
    assert any(text[b.rune_start :].startswith("第二章") for b in chinese_boundaries)
    assert [b.rune_start for b in all_boundaries] == sorted(
        b.rune_start for b in all_boundaries
    )


def test_structural_scanner_ignores_markers_inside_backtick_fences():
    text = (
        "1. Actual\n"
        + "Real section body. " * 20
        + "\n```text\n2. Not a section\n````\n"
        + "3. Another actual\n"
        + "More body. " * 20
    )
    boundaries = find_heuristic_boundaries(text)
    assert any(text[b.rune_start :].startswith("1. Actual") for b in boundaries)
    assert not any(text[b.rune_start :].startswith("2. Not a section") for b in boundaries)
    assert any(text[b.rune_start :].startswith("3. Another actual") for b in boundaries)


def test_boundaries_inside_protected_math_are_removed_but_edges_remain():
    text = "Before\n$$\n1. equation step\n$$\nAfter"
    spans = [(text.index("$$"), text.rindex("$$") + 2)]
    inside = text.index("1. equation")
    edge = spans[0][0]
    boundaries = [Boundary(inside, 90), Boundary(edge, 90)]
    assert drop_bounds_inside_spans(boundaries, spans) == [Boundary(edge, 90)]


def test_large_structural_blocks_delegate_to_legacy_without_exceeding_budget():
    huge = "This is a long sentence. " * 100
    text = "1. Intro\n" + huge
    chunks = split_by_heuristics(
        text,
        SplitterConfig(chunk_size=200, separators=(". ",)),
    )
    assert len(chunks) >= 5
    assert max(len(chunk.content) for chunk in chunks) <= 400
    assert all(text[chunk.start : chunk.end] == chunk.content for chunk in chunks)


def test_overlap_alignment_prefers_previous_boundary_then_newline():
    runes = list("alpha\nbeta\ngamma\ndelta")
    assert apply_overlap_aligned(runes, 17, 8, [Boundary(0, 0), Boundary(12, 90)]) == 12
    assert apply_overlap_aligned(runes, 17, 2, []) == 15


def test_auto_dispatch_uses_heuristic_tier_and_matches_diagnostics_output():
    body = "Detailed body sentence describing a numbered section. " * 3
    text = "".join(
        f"{index}. Section {index}\n{body}\n"
        for index in range(1, 6)
    )
    config = SplitterConfig(chunk_size=400, chunk_overlap=20, strategy="auto")
    chunks, diagnostics = split_with_diagnostics(text, config)
    assert chunks
    assert diagnostics.selected_tier == "heuristic"
    assert diagnostics.tier_chain == ("heuristic", "legacy")


def test_explicit_heuristic_reverts_to_legacy_for_unstructured_text():
    text = "plain prose without structural cues " * 6
    chunks, diagnostics = split_with_diagnostics(
        text,
        SplitterConfig(chunk_size=100, strategy="heuristic"),
    )
    assert chunks
    assert diagnostics.selected_tier == "legacy"
    assert diagnostics.rejected[0].tier == "heuristic"
