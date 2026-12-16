from rag_agentic.agent.persist import (
    _compact_historical_output,
    _shell_headline,
    compact_tool_output_for_history,
    sanitize_agent_steps_for_storage,
    sanitize_tool_data_for_client,
    sanitize_tool_data_for_persist,
    sanitize_tool_result_for_client,
    should_omit_raw_tool_output,
    stream_content_for_tool_result,
)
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


def test_client_metadata_omits_duplicate_output_but_keeps_approved_change_markers():
    result = ToolResult(
        success=True,
        output="large structured result",
        data={
            "display_type": "knowledge_chunks_list",
            "knowledge_title": "guide.pdf",
            "fetched_chunks": 2,
            "total_chunks": 5,
            "chunks": [{"content": "large"}],
        },
    )
    assert should_omit_raw_tool_output("read_document", result.data)
    meta = sanitize_tool_result_for_client("read_document", result)
    assert "output" not in meta
    assert "chunks" not in meta
    assert meta["fetched_chunks"] == 2

    change = {"data_change": {"operation": "wiki.update", "area": "wiki"}}
    assert sanitize_tool_data_for_client("wiki_write_page", change) == change
    assert sanitize_tool_data_for_client("other_tool", change) == {}
    assert sanitize_tool_data_for_persist("wiki_write_page", change) == {}


def test_failed_script_history_rebuilds_stdout_and_keeps_error():
    stdout = "Column X is missing: 项目名称"
    result = ToolResult(
        success=False,
        output="Script output omitted from history",
        error="script exited with status 1",
        data={"display_type": "shell_exec", "command": "charts.py", "exit_code": 1, "stdout": stdout},
    )

    history = compact_tool_output_for_history("execute_skill_script", result)

    assert stdout in history
    assert "Error: script exited with status 1" in history
    assert "omitted from history" not in history


def test_file_history_keeps_path_diff_stat_and_stream_headline_is_compact():
    result = ToolResult(
        success=True,
        output="verbose tool payload",
        data={
            "display_type": "edit_sandbox_file",
            "path": "/workspace/report.py",
            "size": 90,
            "replacements": 2,
            "added_lines": 5,
            "removed_lines": 3,
        },
    )
    assert compact_tool_output_for_history("edit_sandbox_file", result) == (
        "Edited /workspace/report.py (+5 -3, 2 replacement(s), 90 bytes)"
    )
    assert stream_content_for_tool_result(
        "shell_exec", True, "", {"command": "ls", "exit_code": 0}
    ) == "shell_exec exit=0 command=ls"


def test_history_compaction_preserves_utf8_and_shell_headline_trims_on_byte_boundary():
    output = "中" * 2000
    compacted = _compact_historical_output(output)
    marker = "\n...[historical tool output compacted]...\n"
    head, tail = compacted.split(marker)
    assert len(compacted.encode("utf-8")) <= 4096
    assert output.startswith(head)
    assert output.endswith(tail)
    assert "�" not in compacted

    command = "x" + "中" * 100
    headline = _shell_headline({"command": command, "exit_code": 1})
    assert headline.endswith("...")
    assert headline.count("中") == 79


def test_structured_output_only_omits_raw_text_for_string_display_type():
    assert should_omit_raw_tool_output("custom", {"display_type": "cards"})
    assert not should_omit_raw_tool_output("custom", {"display_type": 5})
    assert not should_omit_raw_tool_output("custom", None)
