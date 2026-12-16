"""Trim agent tool payloads before storing them in durable transcripts.

This is the storage-side counterpart of Go's
``internal/agent/tools/persist.go``. It leaves live turn state untouched while
removing binary/duplicate payloads and bounding historical shell output.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from rag_agentic.models.agent import AgentStep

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
            for field in _STRIP_FIELDS_BY_DISPLAY.get(display_type, ()):
                data.pop(field, None)
            for field in _STRIP_FIELDS_BY_TOOL.get(call.name, ()):
                data.pop(field, None)
            # Change notifications are transient UI state, not history.
            data.pop("data_change", None)
            for field in ("stdout", "stderr"):
                if isinstance(data.get(field), str):
                    data[field] = _compact_historical_output(data[field])
            result.data = data
    return stored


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
        if not data.get("answered"):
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
    return str(value).strip() if value is not None else ""


def _integer(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    return 0
