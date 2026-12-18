from rag_agentic.agent.tool_output import truncate_tool_output


def test_truncation_preserves_head_tail_and_counts_unicode_characters():
    output = "先頭" * 1_000 + "中間" * 4_000 + "末尾" * 1_000

    result = truncate_tool_output(output, 1_000)

    assert len(result) <= 1_000
    assert result.startswith("先頭")
    assert result.endswith("末尾")
    assert "output truncated" in result
    assert "12000 → 1000 chars" in result


def test_short_exact_and_disabled_limits_return_original_text():
    exact = "x" * 100
    assert truncate_tool_output(exact, 100) is exact
    assert truncate_tool_output(exact, 0) is exact
    assert truncate_tool_output(exact, -10) is exact


def test_small_positive_budget_returns_a_bounded_prefix_without_marker():
    result = truncate_tool_output("漢字" * 200, 100)
    assert result == "漢字" * 50
