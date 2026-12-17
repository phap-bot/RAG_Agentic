from rag_agentic.chunking import (
    Chunk,
    SplitterConfig,
    default_config,
    derive_parent_child_configs,
    ensure_defaults,
    merge_breadcrumbs,
    normalize_line_endings,
    normalize_splitter_config,
    profile_document,
    resolve_chain_with_profile,
    select_strategy,
    validate_chunks,
)


def test_profile_document_counts_markdown_structure_and_dominant_level():
    document = (
        "# Title\nSome intro text here.\n\n"
        "## Section 1\nBody of section 1.\n\n"
        "## Section 2\nBody of section 2.\n\n"
        "### Subsection 2.1\nDetail.\n\n"
        "## Section 3\nMore body."
    )
    profile = profile_document(document)
    assert profile.md_heading_counts == {1: 1, 2: 3, 3: 1}
    assert profile.md_heading_total == 5
    assert profile.dominant_heading_level() == 2
    assert profile.total_chars == len(document)
    assert profile.total_lines == len(document.split("\n"))


def test_profile_dominant_level_falls_back_to_deepest_present():
    profile = profile_document("# Single H1\n## H2 a\n## H2 b\n")
    assert profile.dominant_heading_level() == 2


def test_profile_counts_multilingual_chapters_separators_tables_and_footers():
    document = (
        "Kapitel 1: Einführung\nPAGE 1 OF 2\n\n"
        "第一章 引言\n| col a | col b |\n| --- | --- |\n\n"
        "Section IV: Findings\n---\n\f\n"
    )
    profile = profile_document(document)
    assert profile.german_chapter_count == 1
    assert profile.chinese_chapter_count == 1
    assert profile.english_chapter_count == 1
    assert profile.repeated_footer_count == 1
    assert profile.visual_sep_count == 1
    assert profile.form_feed_count == 1
    assert profile.has_tables


def test_profile_skips_fenced_code_for_structure_and_statistics():
    document = "Intro\n```md\n# not a heading\nChapter 1: not a chapter\n```\n# Real heading\n"
    profile = profile_document(document)
    assert profile.has_code
    assert profile.md_heading_counts == {1: 1}
    assert profile.english_chapter_count == 0


def test_profile_empty_and_line_statistics_are_stable():
    assert profile_document("").total_lines == 0
    profile = profile_document("short\nthis is a longer line of text\nanother line here")
    assert profile.total_lines == 3
    assert profile.avg_line_len > 0
    assert profile.std_line_len > 0


def test_strategy_selection_orders_heading_then_heuristic_then_legacy():
    heading_doc = "# A\nbody\n## B\nbody\n## C\nbody\n## D\nbody"
    assert select_strategy(profile_document(heading_doc))[0] == "heading"
    heuristic_doc = "Kapitel 1: Foo\nbody body body\n\nKapitel 2: Bar\nbody body body\n\n"
    assert select_strategy(profile_document(heuristic_doc)) == ("heuristic", "legacy")
    assert select_strategy(profile_document("plain unstructured text")) == ("legacy",)


def test_explicit_strategy_chains_skip_profiling_and_auto_includes_profile():
    assert resolve_chain_with_profile("# H", SplitterConfig(strategy="heading")) == (
        ("heading", "legacy"),
        None,
    )
    assert resolve_chain_with_profile("# H", SplitterConfig(strategy="recursive")) == (
        ("legacy",),
        None,
    )
    chain, profile = resolve_chain_with_profile(
        "# A\n## B\n## C\n## D", SplitterConfig(strategy="auto")
    )
    assert chain[0] == "heading"
    assert profile is not None


def test_chunk_validation_rejects_broken_outputs_with_reasons():
    assert validate_chunks([], 100, 50).reason == "no chunks produced"
    assert validate_chunks([Chunk("x")], 500, 100).reason == "single chunk for large document"
    tiny = [Chunk("x") for _ in range(12)] + [Chunk("tail")]
    assert validate_chunks(tiny, 1000, 100).reason == "too many tiny chunks"
    small = [Chunk("x" * 20) for _ in range(3)]
    assert validate_chunks(small, 500, 100).reason == "all chunks far below target size"
    oversized = [Chunk("x" * 201), Chunk("tail")]
    assert validate_chunks(oversized, 205, 100).reason == "chunk exceeds 2x target size"
    assert validate_chunks([Chunk("x" * 50), Chunk("tail")], 51, 100).ok


def test_config_defaults_preserve_explicit_zero_overlap_and_clamp_bad_values():
    public_default = default_config()
    assert (public_default.chunk_size, public_default.chunk_overlap) == (512, 80)
    empty = ensure_defaults(SplitterConfig())
    assert (empty.chunk_size, empty.chunk_overlap) == (512, 80)
    assert empty.separators == ("\n\n", "\n", "。")

    explicit = ensure_defaults(SplitterConfig(chunk_size=400, chunk_overlap=0))
    assert explicit.chunk_overlap == 0
    clamped = ensure_defaults(SplitterConfig(chunk_size=100, chunk_overlap=90))
    assert clamped.chunk_overlap == 50
    negative = normalize_splitter_config(SplitterConfig(chunk_size=100, chunk_overlap=-1))
    assert negative.chunk_overlap == 80


def test_token_limit_clamps_chunk_size_but_not_base_normalization():
    config = SplitterConfig(chunk_size=4000, token_limit=100, languages=("en",))
    assert ensure_defaults(config).chunk_size == 360
    assert normalize_splitter_config(config).chunk_size == 4000


def test_parent_child_config_derivation_copies_only_documented_fields():
    base = SplitterConfig(
        chunk_size=1200,
        chunk_overlap=80,
        separators=("\n", ". "),
        strategy="heading",
        token_limit=200,
        languages=("zh",),
    )
    parent, child = derive_parent_child_configs(base, 0, 0)
    assert (parent.chunk_size, parent.chunk_overlap) == (4096, 80)
    assert parent.token_limit == 0
    assert (child.chunk_size, child.chunk_overlap) == (384, 76)
    assert child.token_limit == 200
    assert parent.languages == child.languages == ("zh",)


def test_line_endings_and_breadcrumb_seam_normalization():
    assert normalize_line_endings("a\r\nb\rc") == "a\nb\nc"
    assert normalize_line_endings("a\nb") == "a\nb"
    assert merge_breadcrumbs("# Top\n## A", "  ## A  \n### A1") == "# Top\n## A\n### A1"
    assert merge_breadcrumbs("# Top", "# Top") == "# Top"
    assert merge_breadcrumbs("# Top", "## Other") == "# Top\n## Other"
