from rag_agentic.agent.persist import sanitize_agent_steps_for_storage
from rag_agentic.models.agent import AgentStep, AgentToolCall, ToolResult


def test_storage_sanitizer_removes_raw_file_data_and_copies_live_state():
    step = AgentStep(tool_calls=[AgentToolCall(
        name="read_file",
        result=ToolResult(
            success=True,
            output="file body",
            data={"content": "file body", "content_base64": "Ynl0ZXM=", "path": "a.txt"},
            images=["data:image/png;base64,large"],
        ),
    )])

    stored = sanitize_agent_steps_for_storage([step])

    assert stored[0] is not step
    assert stored[0].tool_calls[0].result.data == {"path": "a.txt"}
    assert stored[0].tool_calls[0].result.images == []
    assert step.tool_calls[0].result.data["content"] == "file body"
    assert step.tool_calls[0].result.images


def test_storage_sanitizer_compacts_shell_history_and_stream_fields():
    output = "é" * 5000
    step = AgentStep(tool_calls=[AgentToolCall(
        name="shell_exec",
        result=ToolResult(
            success=True,
            output=output,
            data={"display_type": "shell_exec", "stdout": output, "stderr": "tail", "data_change": {"x": 1}},
        ),
    )])

    stored = sanitize_agent_steps_for_storage([step])[0].tool_calls[0].result

    assert "historical tool output compacted" in stored.output
    assert len(stored.output.encode("utf-8")) <= 4096
    assert len(stored.data["stdout"].encode("utf-8")) <= 4096
    assert "data_change" not in stored.data
    assert step.tool_calls[0].result.output == output


def test_storage_sanitizer_summarizes_large_search_payloads():
    step = AgentStep(tool_calls=[AgentToolCall(
        name="search_knowledge",
        result=ToolResult(
            success=True,
            output="large provider response",
            data={
                "display_type": "grep_results",
                "total_matches": 12,
                "document_count": 3,
                "chunk_results": [{"content": "large"}],
            },
        ),
    )])

    stored = sanitize_agent_steps_for_storage([step])[0].tool_calls[0].result

    assert stored.output == (
        "Keyword search found 12 matching chunks across 3 document(s) (details omitted from history)"
    )
    assert stored.data == {"display_type": "grep_results", "total_matches": 12, "document_count": 3}
