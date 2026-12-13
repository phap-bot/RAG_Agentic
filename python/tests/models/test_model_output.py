from rag_agentic.models.agent import ToolResult
from rag_agentic.models.model_context_registry import ModelContextRegistry


def test_search_result_is_rendered_as_registered_model_evidence_without_mutating_storage():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        output="raw tool output stays durable",
        data={
            "display_type": "search_results",
            "mode": "semantic",
            "results": [
                {
                    "chunk_id": "chunk-real",
                    "knowledge_id": "doc-real",
                    "knowledge_base_id": "kb-real",
                    "knowledge_title": "Operator's guide",
                    "content": "Use <safe> handling & keep context.",
                }
            ],
        },
    )

    output = registry.model_tool_result_for_tool("search_knowledge", result)

    assert '<retrieval type="knowledge" mode="semantic">' in output
    assert 'id="doc://1" kb="kb://1" title="Operator&#39;s guide"' in output
    assert 'id="chunk://1" index="0" view="full"' in output
    assert "Use &lt;safe&gt; handling &amp; keep context." in output
    assert "chunk-real" not in output
    assert "doc-real" not in output
    assert "kb-real" not in output
    assert registry.decode_output_text('Evidence <ref id="chunk://1"/>') == (
        'Evidence <kb doc="Operator&#39;s guide" chunk_id="chunk-real" kb_id="kb-real" />'
    )
    assert result.output == "raw tool output stays durable"


def test_search_model_view_notes_omitted_candidates_and_partial_failures():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        data={
            "display_type": "search_results",
            "results": [{"chunk_id": "chunk-a", "content": "Evidence"}],
            "omitted_for_budget": 3,
            "retrieval_shown": 2,
            "retrieval_candidates": 9,
            "partial_failures": ["Archive KB: timeout"],
        },
    )

    output = registry.model_tool_result_for_tool("search_knowledge", result)

    assert '<omitted count="3" reason="output_budget">' in output
    assert '<subset shown="2" candidates="9">' in output
    assert "top 2 of 9 candidate passages" in output
    assert "Archive KB: timeout — these knowledge bases were not searched." in output


def test_search_model_view_reports_actual_mode_and_knowledge_base_fallback():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        data={
            "display_type": "search_results",
            "mode": "semantic",
            "requested_mode": "keyword",
            "results": [
                {
                    "chunk_id": "chunk-a",
                    "knowledge_id": "doc-a",
                    "knowledge_base_id": "faq-kb",
                    "content": "FAQ evidence",
                }
            ],
            "mode_fallbacks": [
                {
                    "knowledge_base_id": "faq-kb",
                    "mode": "semantic",
                    "reason": "FAQ bases are indexed for semantic search only",
                }
            ],
        },
    )

    output = registry.model_tool_result_for_tool("search_knowledge", result)

    assert '<retrieval requested_mode="keyword" type="knowledge" mode="semantic">' in output
    assert (
        '<mode_fallback kb="kb://1" mode="semantic" '
        'reason="FAQ bases are indexed for semantic search only" />' in output
    )
    assert "faq-kb" not in output


def test_opaque_mcp_payload_is_not_reinterpreted_as_knowledge_evidence():
    registry = ModelContextRegistry()
    external_payload = '{"chunk_id":"external-17","url":"https://example.com/article"}'
    result = ToolResult(success=True, output=external_payload)

    output = registry.model_tool_result_for_tool("call_mcp_tool", result)

    assert output == external_payload
    assert registry.decode_output_text('<ref id="chunk://1"/>') == ""


def test_failed_tool_view_preserves_output_and_error_and_live_output_files():
    registry = ModelContextRegistry()
    failed = registry.model_tool_result_for_tool(
        "shell_exec",
        ToolResult(success=False, output="compiler details", error="exit code 1"),
    )
    completed = registry.model_tool_result_for_tool(
        "shell_exec",
        ToolResult(success=True, output="generated", output_files=["sandbox:report.pdf"]),
    )

    assert failed == "compiler details\n\nError: exit code 1"
    assert completed == "generated\nOutput files: `sandbox:report.pdf`"


def test_tool_image_sources_use_handles_registered_by_structured_search_results():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        images=["data:image/png;base64,bytes"],
        data={
            "display_type": "search_results",
            "results": [{"chunk_id": "chunk-chart", "content": "Quarterly chart"}],
            "context_images": ["chunk-chart"],
        },
    )

    registry.model_tool_result_for_tool("search_knowledge", result)
    note = registry.tool_image_sources_note(result)

    assert "Image 1: chunk chunk://1." in note
    assert "chunk-chart" not in note


def test_read_document_model_view_includes_document_metadata_and_pagination():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        data={
            "display_type": "knowledge_chunks_list",
            "knowledge_id": "doc-real",
            "knowledge_title": "Engine Manual",
            "total_chunks": 12,
            "fetched_chunks": 2,
            "offset": 4,
            "next_offset": 6,
            "document": {
                "knowledge_id": "doc-real",
                "title": "Engine Manual",
                "source": "File Upload",
                "file_type": "pdf",
                "parse_status": "completed",
                "chunk_count": 12,
                "description": "How the engine works",
                "metadata": {"region": "EU", "author": "Ada"},
            },
            "chunks": [
                {
                    "chunk_id": "chunk-4",
                    "chunk_index": 4,
                    "content": "four",
                    "knowledge_base": "kb-real",
                },
                {
                    "chunk_id": "chunk-5",
                    "chunk_index": 5,
                    "content": "five",
                    "knowledge_base": "kb-real",
                },
            ],
        },
    )

    output = registry.model_tool_result_for_tool("read_document", result)

    assert '<retrieval type="knowledge" mode="deep_read">' in output
    assert '<document id="doc://1" kb="kb://1" title="Engine Manual">' in output
    assert '<info source="File Upload" file_type="pdf" parse_status="completed" chunk_count="12">' in output
    assert "<description>How the engine works</description>" in output
    assert "<metadata>author: Ada; region: EU</metadata>" in output
    assert '<chunk id="chunk://1" index="4" view="full">' in output
    assert '<pagination next_offset="6" remaining="6" />' in output
    assert "doc-real" not in output


def test_list_documents_model_view_registers_navigation_handles_and_pages():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        data={
            "display_type": "document_info",
            "knowledge_base_id": "kb-real",
            "total_docs": 3,
            "page": 1,
            "page_size": 2,
            "next_page": 2,
            "documents": [
                {
                    "knowledge_id": "doc-a",
                    "title": "Alpha",
                    "file_type": "pdf",
                    "parse_status": "completed",
                    "updated_at": "2026-03-04T05:06:07Z",
                    "description": "First",
                },
                {
                    "knowledge_id": "doc-b",
                    "title": "Beta",
                    "file_type": "md",
                    "parse_status": "completed",
                },
            ],
        },
    )

    output = registry.model_tool_result_for_tool("list_documents", result)

    assert '<documents kb="kb://1" total="3" page="1" next_page="2">' in output
    assert '<document id="doc://1" title="Alpha" file_type="pdf" parse_status="completed" updated_at="2026-03-04">' in output
    assert "<description>First</description>" in output
    assert '<document id="doc://2" title="Beta"' in output
    assert "doc-a" not in output
    assert "kb-real" not in output


def test_web_search_registers_citable_pages_and_marks_search_evidence_unverified():
    registry = ModelContextRegistry()
    result = ToolResult(
        success=True,
        data={
            "display_type": "web_search_results",
            "count_clamped": True,
            "count_requested": 25,
            "count_maximum": 10,
            "results": [
                {
                    "title": "Example",
                    "url": "https://example.com/article",
                    "snippet": "A short search result",
                    "content": "Additional provider evidence",
                    "published_at": "2026-01-02",
                }
            ],
        },
    )

    output = registry.model_tool_result_for_tool("web_search", result)

    assert '<retrieval type="web" mode="search" trust="untrusted">' in output
    assert '<page id="url://1" title="Example">' in output
    assert '<evidence type="search_summary" verified="false" />' in output
    assert "<domain>example.com</domain>" in output
    assert "<match>A short search result</match>" in output
    assert "https://example.com/article" not in output
    assert '<count_clamped requested="25" maximum="10">' in output
    assert registry.decode_output_text('<ref id="url://1"/>') == (
        '<web url="https://example.com/article" title="Example" />'
    )


def test_web_search_limits_untrusted_provider_text_by_character_budget():
    registry = ModelContextRegistry()
    long_text = "证据" * 2_000
    output = registry.model_tool_result_for_tool(
        "web_search",
        ToolResult(
            success=True,
            data={
                "display_type": "web_search_results",
                "results": [
                    {"url": "https://example.com/long", "content": long_text},
                ],
            },
        ),
    )

    assert '<content truncated="true">' in output
    assert long_text not in output


def test_web_fetch_preserves_partial_failures_and_renders_even_when_overall_result_failed():
    registry = ModelContextRegistry()
    output = registry.model_tool_result_for_tool(
        "web_fetch",
        ToolResult(
            success=False,
            error="one requested page failed",
            data={
                "display_type": "web_fetch_results",
                "results": [
                    {
                        "url": "https://example.com/ok",
                        "status": "success",
                        "raw_content": "verified page content",
                    },
                    {
                        "url": "https://example.com/forbidden",
                        "status": "failed",
                        "retryable": False,
                        "error_code": "http_403",
                        "error_message": "access denied",
                    },
                ],
            },
        ),
    )

    assert '<page id="url://1" status="success" view="excerpt">' in output
    assert "verified page content" in output
    assert '<page id="url://2" status="failed" retryable="false" error_code="http_403">' in output
    assert "access denied" in output
    assert "failed URLs do not invalidate successful evidence" in output
    assert "Error: one requested page failed" not in output


def test_web_fetch_all_failures_explain_evidence_limits_and_retry_status():
    registry = ModelContextRegistry()
    output = registry.model_tool_result_for_tool(
        "web_fetch",
        ToolResult(
            success=True,
            data={
                "display_type": "web_fetch_results",
                "results": [
                    {
                        "url": "https://example.com/dns",
                        "status": "failed",
                        "retryable": True,
                        "error_code": "dns_failed",
                        "error_message": "DNS lookup failed",
                    }
                ],
            },
        ),
    )

    assert 'status="failed" retryable="true" error_code="dns_failed"' in output
    assert "use another relevant source" in output
    assert "page content was not verified" in output
