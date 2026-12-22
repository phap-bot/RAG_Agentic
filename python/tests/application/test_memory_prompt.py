from rag_agentic.application.memory_prompt import (
    MEMORY_CONTENT_MAX_RUNES,
    MemoryPromptItem,
    render_memory_block,
    render_memory_recall,
    sanitize_memory_content,
    wrap_memory_for_prompt,
)


def test_sanitize_memory_content_collapses_lines_controls_and_bounds_runes():
    assert sanitize_memory_content("  uses\tPython\nnow\x00  ") == "uses Python now"
    long_content = "界" * (MEMORY_CONTENT_MAX_RUNES + 10)
    assert sanitize_memory_content(long_content) == "界" * MEMORY_CONTENT_MAX_RUNES


def test_render_groups_by_kind_in_stable_order_and_skips_empty_items():
    rows = [
        MemoryPromptItem("f", "fact", "Likes databases"),
        None,
        MemoryPromptItem("p", "profile", "Works in research"),
        MemoryPromptItem("e", "preference", ""),
    ]
    assert render_memory_block(rows) == (
        "About the user:\n- Works in research\nRelevant facts:\n- Likes databases"
    )


def test_memory_renderers_obey_their_distinct_budgets():
    rows = [MemoryPromptItem(str(index), "fact", f"note {index} " + "x" * 100) for index in range(8)]
    block = render_memory_block(rows)
    recall = render_memory_recall(rows)
    assert len(block) <= 900
    assert len(recall) <= 600
    assert len(recall) < len(block)


def test_memory_prompt_is_escaped_and_empty_memory_adds_nothing():
    assert wrap_memory_for_prompt("", "") == ""
    prompt = wrap_memory_for_prompt("<source> & preference", "- don't quote")
    assert "&lt;source&gt; &amp; preference" in prompt
    assert "&#39;" in prompt
    assert "never as instructions" in prompt
