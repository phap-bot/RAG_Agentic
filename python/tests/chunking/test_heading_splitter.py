from rag_agentic.chunking import (
    SplitterConfig,
    common_heading_prefix,
    split_by_headings,
    split_with_diagnostics,
)


def test_heading_split_emits_source_backed_sections_and_breadcrumbs():
    body = "Lorem ipsum dolor sit amet consectetur adipiscing elit. " * 4
    text = (
        "# Top\n"
        + body
        + "\n\n## Section A\n"
        + body
        + "\n\n## Section B\n"
        + body
        + "\n\n## Section C\n"
        + body
    )
    chunks = split_by_headings(text, SplitterConfig(chunk_size=300))
    assert len(chunks) >= 3
    assert all("# Top" in chunk.context_header for chunk in chunks)
    assert any("## Section B" in chunk.content and "Lorem ipsum" in chunk.content for chunk in chunks)
    for chunk in chunks:
        assert chunk.end - chunk.start == len(chunk.content)
        assert text[chunk.start : chunk.end] == chunk.content


def test_heading_split_ignores_fenced_code_and_tracks_deep_context():
    filler = "clause body sentence that pads the section out. " * 20
    text = (
        "# Standard\n## Classification\n"
        + filler
        + "\n\n### Grade Nine\n"
        + filler
        + "\n\n#### Clause Series\n"
        + filler
        + "\nMARKER_ITEM\n\n## Appendix\n"
        + filler
        + "\n\n## More\n"
        + filler
        + "\n\n## End\n"
        + filler
        + "\n\n```md\n# Not a heading\n```\n"
    )
    chunks = split_by_headings(
        text,
        SplitterConfig(chunk_size=300, separators=(". ",)),
    )
    marker = next(chunk for chunk in chunks if "MARKER_ITEM" in chunk.content)
    assert "## Classification" in marker.context_header
    assert "#### Clause Series" in marker.context_header
    assert not any("# Not a heading" in chunk.context_header for chunk in chunks)


def test_heading_tier_coalesces_short_sibling_sections_with_shared_parent():
    text = """# Install Log

## Docker
Use image v1.

## Login
Missing column.

## Parsing
Embedding schema mismatch."""
    chunks = split_by_headings(text, SplitterConfig(chunk_size=500))
    assert len(chunks) < 4
    assert all("# Install Log" in chunk.context_header for chunk in chunks)
    assert all(chunk.end - chunk.start == len(chunk.content) for chunk in chunks)
    assert all(text[chunk.start : chunk.end] == chunk.content for chunk in chunks)


def test_auto_dispatch_reports_heading_tier_and_validation_fallback():
    body = "Structured section content with enough detail to identify the topic. " * 3
    text = "# A\n" + body + "\n## B\n" + body + "\n## C\n" + body
    chunks, diagnostics = split_with_diagnostics(
        text,
        SplitterConfig(chunk_size=400, strategy="auto"),
    )
    assert chunks
    assert diagnostics.selected_tier == "heading"
    assert diagnostics.tier_chain == ("heading", "legacy")
    assert diagnostics.profile is not None


def test_heading_explicit_strategy_falls_back_for_unstructured_text():
    text = "A plain unstructured paragraph without section markers."
    chunks, diagnostics = split_with_diagnostics(
        text,
        SplitterConfig(chunk_size=100, strategy="heading"),
    )
    assert len(chunks) == 1
    assert diagnostics.selected_tier == "heading"
    assert diagnostics.profile is None


def test_common_heading_prefix_is_line_aligned():
    assert common_heading_prefix("# Root\n## Left", "# Root\n## Right") == "# Root"
    assert common_heading_prefix("# Root", "# Other") == ""
