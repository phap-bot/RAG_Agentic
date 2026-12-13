from rag_agentic.models.agent import ToolResult
from rag_agentic.models.model_context_registry import ModelContextRegistry


def test_mcp_source_candidates_preserve_payload_and_external_ids():
    registry = ModelContextRegistry()
    body = (
        "[MCP result]\n"
        r'{"url":"https:\/\/example.com\/article?a=1\u0026b=2","chunk_id":"foreign-id"}'
        "\n[Article](https://example.com/article?a=1&b=2)"
        "\n[Wiki](https://example.com/Function_(math))。"
        "\n[HTML](https://example.com/page?x=1&amp;y=2)"
        "\nhttps://user:pass@example.com/private javascript:alert(1) https://"
    )
    result = ToolResult(success=True, output=body)

    model_view = registry.model_tool_result_for_tool("call_mcp_tool", result)

    assert result.output == body
    assert model_view.startswith(body)
    sidecar = model_view[len(body) :]
    assert sidecar.count("<source ") == 3
    assert 'url="https://example.com/article?a=1&amp;b=2"' in sidecar
    assert 'url="https://example.com/Function_(math)"' in sidecar
    assert 'url="https://example.com/page?x=1&amp;y=2"' in sidecar
    assert "user:pass" not in sidecar
    assert registry.sources.chunk_handle("foreign-id")[1] is False
    assert "<web url=\"https://example.com/article?a=1&amp;b=2\"" in registry.decode_output_text(
        '<ref id="url://1"/>'
    )


def test_mcp_candidates_are_stable_bounded_and_only_for_successful_external_results():
    registry = ModelContextRegistry()
    body = "\n".join(f"https://example.com/{index}" for index in range(60))
    result = ToolResult(success=True, output=body)

    first = registry.model_tool_result_for_tool("call_mcp_tool", result)
    second = registry.model_tool_result_for_tool("call_mcp_tool", result)

    assert first.count("<source ") == 50
    assert second == first

    for tool_name, success, citations_enabled in (
        ("discover_mcp_tools", True, True),
        ("read_file", True, True),
        ("call_mcp_tool", False, True),
        ("mcp_external_search", False, True),
        ("call_mcp_tool", True, False),
    ):
        registry = ModelContextRegistry(citations_enabled=citations_enabled)
        output = registry.model_tool_result_for_tool(
            tool_name,
            ToolResult(success=success, output="https://example.com/page"),
        )
        assert "<external_source_candidates>" not in output
        assert registry.decode_output_text('<ref id="url://1"/>') == ""


def test_mcp_results_without_links_remain_unchanged():
    registry = ModelContextRegistry()

    output = registry.model_tool_result_for_tool(
        "call_mcp_tool", ToolResult(success=True, output="No links")
    )

    assert output == "No links"
