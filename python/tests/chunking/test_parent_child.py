from rag_agentic.chunking import (
    SplitterConfig,
    split_parent_child,
    split_parent_child_with_diagnostics,
    split_text_parent_child,
)


def _assert_source_offsets(text, result):
    covered = [False] * len(text)
    for seq, child in enumerate(result.children):
        assert child.seq == seq
        assert 0 <= child.start < child.end <= len(text)
        span = child.end - child.start
        assert child.content[-span:] == text[child.start : child.end]
        for offset in range(child.start, child.end):
            covered[offset] = True
        if child.parent_index >= 0:
            assert child.parent_index < len(result.parents)
            parent = result.parents[child.parent_index]
            assert parent.start <= child.start <= child.end <= parent.end
    assert all(covered), "every source code point must belong to a child"


def test_legacy_and_adaptive_parent_child_map_synthetic_table_headers():
    for newline, row in (
        ("\n", "| apple | red |"),
        ("\n", "| 苹果🍎 | 北京 |"),
        ("\r\n", "| 苹果🍎 | 北京 |"),
    ):
        header = f"| Item | City |{newline}| --- | --- |{newline}"
        text = "Intro" + newline + header + (row + newline) * 3 + "| last | row |" + newline
        parent_config = SplitterConfig(
            chunk_size=80,
            chunk_overlap=5,
            separators=("\n\n", "\n"),
            strategy="legacy",
        )
        child_config = SplitterConfig(
            chunk_size=12,
            chunk_overlap=5,
            separators=("\n\n", "\n"),
            strategy="legacy",
        )
        for splitter in (split_text_parent_child, split_parent_child):
            result = splitter(text, parent_config, child_config)
            assert result.children
            assert any(len(parent.content) > parent.end - parent.start for parent in result.parents)
            _assert_source_offsets(text, result)


def test_adaptive_parent_child_enriches_child_breadcrumbs_and_diagnostics():
    body = "Lorem ipsum dolor sit amet. " * 30
    text = (
        "# Chapter\n"
        + body
        + "\n\n## Section A\n"
        + body
        + "\n\n## Section B\n"
        + body
        + "\n\n## Section C\n"
        + body
    )
    parent_config = SplitterConfig(chunk_size=1000, chunk_overlap=80, strategy="auto")
    child_config = SplitterConfig(chunk_size=200, chunk_overlap=20, strategy="auto")
    result, diagnostics = split_parent_child_with_diagnostics(
        text, parent_config, child_config
    )
    assert result.children
    assert any("## Section" in child.context_header for child in result.children)
    assert diagnostics.profile is not None
    _assert_source_offsets(text, result)
    assert split_parent_child(text, parent_config, child_config) == result


def test_parent_child_handles_empty_text_and_parent_without_split_children():
    empty = split_parent_child("", SplitterConfig(), SplitterConfig())
    assert empty.parents == ()
    assert empty.children == ()

    text = "One small source block."
    result = split_parent_child(
        text,
        SplitterConfig(chunk_size=100, chunk_overlap=0, strategy="legacy"),
        SplitterConfig(chunk_size=100, chunk_overlap=0, strategy="legacy"),
    )
    assert result.parents == ()
    assert len(result.children) == 1
    assert result.children[0].parent_index == -1
    assert result.children[0].content == text
