"""Trim agent tool payloads before storing them in durable transcripts.

This is the storage-side counterpart of Go's
``internal/agent/tools/persist.go``. It leaves live turn state untouched while
removing binary/duplicate payloads and bounding historical shell output.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from rag_agentic.models.agent import AgentStep, ToolResult

_HISTORICAL_OUTPUT_BYTES = 4 * 1024
_SANDBOX_CONTENT_TOOLS = frozenset(
    {"shell_exec", "read_file", "read_sandbox_file", "execute_skill_script"}
)
_IMAGE_STRIP_TOOLS = frozenset({"local_browser", "search_knowledge", "read_file"})
_STRIP_FIELDS_BY_TOOL = {
    "read_file": {"content", "content_base64", "instructions"},
    "shell_exec": {"content", "content_base64"},
    "read_sandbox_file": {"content", "content_base64"},
    "write_sandbox_file": {"content", "content_base64"},
    "edit_sandbox_file": {"content", "content_base64"},
}
_STRIP_FIELDS_BY_DISPLAY = {
    "knowledge_chunks_list": {"chunks"},
    "grep_results": {"chunk_results"},
}
_CLIENT_STRIP_FIELDS_BY_TOOL = _STRIP_FIELDS_BY_TOOL
_DATA_CHANGE_TOOLS = frozenset(
    {
        "run_operation",
        "wiki_write_page",
        "wiki_replace_text",
        "wiki_rename_page",
        "wiki_delete_page",
        "wiki_update_issue",
    }
)


def sanitize_agent_steps_for_storage(steps: list[AgentStep]) -> list[AgentStep]:
    """Return bounded, storage-safe steps without mutating the live run."""
    stored = deepcopy(steps)
    for step in stored:
        for call in step.tool_calls:
            result = call.result
            if result is None:
                continue
            data = dict(result.data or {})
            display_type = _string(data.get("display_type"))
            if call.name in _IMAGE_STRIP_TOOLS:
                result.images = []
            if call.name in _SANDBOX_CONTENT_TOOLS:
                result.output = _compact_historical_output(result.output)
            elif display_type:
                result.output = _compact_tool_summary(result.success, result.error, data)
            data = sanitize_tool_data_for_persist(call.name, data)
            for field in ("stdout", "stderr"):
                if isinstance(data.get(field), str):
                    data[field] = _compact_historical_output(data[field])
            result.data = data
    return stored


def should_omit_raw_tool_output(_tool_name: str, data: dict[str, Any] | None) -> bool:
    """True when structured card data replaces a tool's raw text output."""
    display_type = data.get("display_type") if data is not None else None
    return isinstance(display_type, str) and bool(display_type)


def sanitize_tool_data_for_persist(
    tool_name: str, data: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Copy tool card data, dropping bulky and transient fields before storage."""
    if data is None:
        return None
    out = _sanitize_tool_data(data, _STRIP_FIELDS_BY_TOOL.get(tool_name, ()))
    out.pop("data_change", None)
    return out


def sanitize_tool_data_for_client(
    tool_name: str, data: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Copy tool card data with live streams intact and only approved change markers."""
    if data is None:
        return None
    omit = _CLIENT_STRIP_FIELDS_BY_TOOL.get(
        tool_name, _STRIP_FIELDS_BY_TOOL.get(tool_name, ())
    )
    out = _sanitize_tool_data(data, omit)
    if tool_name not in _DATA_CHANGE_TOOLS:
        out.pop("data_change", None)
    return out


def sanitize_tool_result_for_client(tool_name: str, result: ToolResult | None) -> dict[str, Any]:
    """Build safe SSE metadata; structured cards suppress duplicate raw output."""
    if result is None:
        return {}
    meta = sanitize_tool_data_for_client(tool_name, dict(result.data or {})) or {}
    if not should_omit_raw_tool_output(tool_name, dict(result.data or {})) and result.output:
        meta["output"] = result.output
    return meta


def stream_content_for_tool_result(
    tool_name: str,
    success: bool,
    error: str,
    data: dict[str, Any] | None,
) -> str:
    """Return the short SSE content field used beside structured tool metadata."""
    if not success:
        return error
    if _is_sandbox_content_tool(tool_name):
        return _shell_headline(data or {})
    if should_omit_raw_tool_output(tool_name, data):
        return _compact_tool_summary(True, error, data or {})
    return ""


def compact_tool_output_for_history(tool_name: str, result: ToolResult | None) -> str:
    """Rebuild the compact tool transcript consumed by later model turns."""
    if result is None:
        return ""
    if _is_sandbox_content_tool(tool_name):
        rebuilt = _compact_sandbox_history(result)
        if rebuilt:
            return rebuilt if result.success else _failed_tool_visible_content(rebuilt, result.error)
    if not result.success:
        return _failed_tool_visible_content(result.output, result.error)
    data = dict(result.data or {})
    if result.output and not should_omit_raw_tool_output(tool_name, data):
        return result.output
    return _compact_tool_summary(result.success, result.error, data)


def _compact_historical_output(value: str) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= _HISTORICAL_OUTPUT_BYTES:
        return value
    marker = b"\n...[historical tool output compacted]...\n"
    kept = _HISTORICAL_OUTPUT_BYTES - len(marker)
    head = kept // 4
    tail = kept - head
    return (encoded[:head].decode("utf-8", errors="ignore") + marker.decode()
            + encoded[-tail:].decode("utf-8", errors="ignore"))


def _sanitize_tool_data(data: dict[str, Any], extra_omit: Any) -> dict[str, Any]:
    out = deepcopy(data)
    display_type = _string(data.get("display_type"))
    for field in _STRIP_FIELDS_BY_DISPLAY.get(display_type, ()):
        out.pop(field, None)
    for field in extra_omit:
        out.pop(field, None)
    return out


def _compact_sandbox_history(result: ToolResult) -> str:
    data = dict(result.data or {})
    if result.output and "omitted from history" not in result.output:
        return _compact_historical_output(result.output)
    if rebuilt := _rebuild_shell_exec_history(data):
        return rebuilt
    return _compact_historical_output(result.output)


def _rebuild_shell_exec_history(data: dict[str, Any]) -> str:
    stdout, stderr = _string(data.get("stdout")), _string(data.get("stderr"))
    if not stdout and not stderr:
        return ""
    headline = f"shell_exec exit={_integer(data.get('exit_code'))}"
    command, work_dir = _string(data.get("command")), _string(data.get("work_dir"))
    if command:
        headline += f" command={command}"
    if work_dir:
        headline += f" work_dir={work_dir}"
    sections = [headline]
    for title, output in (("Stdout", stdout), ("Stderr", stderr)):
        if output:
            block = f"## {title}\n```\n{output}"
            if not output.endswith("\n"):
                block += "\n"
            sections.append(block + "```\n")
    return _compact_historical_output("\n".join(sections))


def _failed_tool_visible_content(output: str, error: str) -> str:
    output, error = output.strip(), error.strip()
    if not output and not error:
        return "Error: tool call failed"
    if not output:
        return "Error: " + error
    if not error or error in output:
        return output
    return output + "\n\nError: " + error


def _is_sandbox_content_tool(tool_name: str) -> bool:
    return tool_name in _SANDBOX_CONTENT_TOOLS


def _compact_tool_summary(success: bool, error: str, data: dict[str, Any]) -> str:
    if not success:
        return "Error: " + error if error else "Error: tool call failed"

    display_type = _string(data.get("display_type"))
    if display_type == "knowledge_chunks_list":
        title = _string(data.get("knowledge_title")) or _string(data.get("knowledge_id"))
        fetched = _integer(data.get("fetched_chunks"))
        total = _integer(data.get("total_chunks"))
        question = _string(data.get("faq_question"))
        if question:
            return f"Loaded FAQ entry: {question} (content omitted from history)"
        if title and total:
            return f"Listed {fetched}/{total} chunks from {title} (content omitted from history)"
        if title:
            return f"Listed chunks from {title} (content omitted from history)"
    elif display_type == "grep_results":
        matches = _integer(data.get("total_matches"))
        documents = _integer(data.get("document_count")) or _integer(data.get("result_count"))
        if matches:
            return f"Keyword search found {matches} matching chunks across {documents} document(s) (details omitted from history)"
    elif display_type == "search_results":
        count = _integer(data.get("result_count")) or _integer(data.get("count"))
        if count:
            return f"Knowledge search returned {count} result(s) (details omitted from history)"
    elif display_type == "shell_exec":
        return _compact_shell_history(data)
    elif display_type in {"write_sandbox_file", "edit_sandbox_file"}:
        path = _string(data.get("path"))
        size = _integer(data.get("size"))
        added, removed = _integer(data.get("added_lines")), _integer(data.get("removed_lines"))
        stat = _diff_stat(added, removed)
        if path and display_type == "write_sandbox_file":
            detail = f"{stat}, " if stat else ""
            return f"Wrote {path} ({detail}{size} bytes)"
        if path:
            count = _integer(data.get("replacements"))
            detail = f"{stat}, " if stat else ""
            return f"Edited {path} ({detail}{count} replacement(s), {size} bytes)"
    elif display_type == "attachment_parsing":
        parsed, skipped = _integer(data.get("parsed_count")), _integer(data.get("skipped_count"))
        if skipped:
            return f"Parsed {parsed} attachment(s), {skipped} skipped (still processing)"
        if parsed:
            return f"Parsed {parsed} attachment(s)"
    elif display_type == "secure_form":
        answered = data.get("answered")
        if not isinstance(answered, bool) or not answered:
            return f"The user did not provide credentials ({_string(data.get('reason')) or 'no answer'})."
        fields = data.get("fields", [])
        field_names = ", ".join(item for item in fields if isinstance(item, str)) if isinstance(fields, list) else ""
        handle = _string(data.get("handle"))
        if not handle:
            return "The user provided credentials (the handle is not kept in history)."
        username = _string(data.get("username"))
        user_text = f"  username: {username}" if username else ""
        return (
            f"The user provided credentials. handle: {handle}  fields: {field_names}{user_text}\n"
            "The handle may have been used or expired; call request_secure_form "
            "again if a fill reports handle_expired."
        )
    elif display_type == "browser_fill_secret":
        statuses = data.get("fields")
        if not isinstance(statuses, dict) or not statuses:
            return "browser_fill_secret finished (statuses are not kept in history)."
        lines = [f"Fill results for {_string(data.get('handle'))}:"]
        lines.extend(
            f"- {name}: {statuses[name]}"
            for name in sorted(statuses)
            if isinstance(statuses[name], str)
        )
        return "\n".join(lines)

    return f"Tool completed ({display_type}; payload omitted from history)" if display_type else "Tool completed (payload omitted from history)"


def _shell_headline(data: dict[str, Any]) -> str:
    command = _string(data.get("command"))
    raw = command.encode("utf-8")
    if len(raw) > 240:
        command = raw[:240].decode("utf-8", errors="ignore") + "..."
    headline = f"shell_exec exit={_integer(data.get('exit_code'))}"
    return headline + (f" command={command}" if command else "")


def _diff_stat(added: int, removed: int) -> str:
    if added and removed:
        return f"+{added} -{removed}"
    if added:
        return f"+{added}"
    if removed:
        return f"-{removed}"
    return ""


def _compact_shell_history(data: dict[str, Any]) -> str:
    stdout, stderr = _string(data.get("stdout")), _string(data.get("stderr"))
    if not stdout and not stderr:
        return _shell_headline(data)
    headline = _shell_headline(data)
    work_dir = _string(data.get("work_dir"))
    if work_dir:
        headline += f" work_dir={work_dir}"
    sections = [headline]
    for title, output in (("Stdout", stdout), ("Stderr", stderr)):
        if output:
            block = f"## {title}\n```\n{output}"
            if not output.endswith("\n"):
                block += "\n"
            sections.append(block + "```\n")
    return _compact_historical_output("\n".join(sections))


def _string(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).strip()


def _integer(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return 0
