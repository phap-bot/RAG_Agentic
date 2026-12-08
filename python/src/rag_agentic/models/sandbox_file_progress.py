"""Live, bounded progress summaries for sandbox file mutation tool calls.

Ported from Tencent/WeKnora's ``internal/models/api/sandbox_file_progress.go``
(see the repository LICENSE). Payloads contain path, counts and a short
preview; complete file contents stay in the tool arguments only.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable, Mapping

from rag_agentic.models.json_field_extractor import JSONFieldExtractor

WRITE_SANDBOX_FILE_NAME = "write_sandbox_file"
EDIT_SANDBOX_FILE_NAME = "edit_sandbox_file"
SANDBOX_FILE_PREVIEW_MAX_LINES = 10
SANDBOX_PROGRESS_MIN_INTERVAL = 0.12


def is_sandbox_mutation_tool(name: str) -> bool:
    return name in (WRITE_SANDBOX_FILE_NAME, EDIT_SANDBOX_FILE_NAME)


def count_content_lines(content: str) -> int:
    if not content:
        return 0
    count = content.count("\n")
    return count if content.endswith("\n") else count + 1


def sandbox_content_preview(content: str) -> str:
    if not content:
        return ""
    value = content.removesuffix("\n")
    start = 0
    for _ in range(SANDBOX_FILE_PREVIEW_MAX_LINES):
        newline = value.find("\n", start)
        if newline < 0:
            return value
        start = newline + 1
    return value[: start - 1]


def close_partial_json(value: str) -> str:
    """Close an unfinished string/array/object for best-effort progress parse."""
    in_string = False
    escaped = False
    stack: list[str] = []
    for char in value:
        if escaped:
            escaped = False
            continue
        if in_string:
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in ("}", "]") and stack and stack[-1] == char:
            stack.pop()

    if not in_string and not escaped and not stack:
        return value
    closed = value
    if escaped:
        closed += "\\"
    if in_string or escaped:
        closed += '"'
    return closed + "".join(reversed(stack))


def parse_partial_json(value: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass
    closed = close_partial_json(value)
    if closed == value:
        return None
    try:
        parsed = json.loads(closed)
        return parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None


def _string_from_map(value: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        item = value.get(key)
        if isinstance(item, str):
            return item
    return ""


def edit_args_line_stats(value: Mapping[str, Any]) -> tuple[int, int]:
    added = removed = 0
    edits = value.get("edits")
    if isinstance(edits, list):
        for raw_edit in edits:
            if not isinstance(raw_edit, dict):
                continue
            old_text = _string_from_map(raw_edit, "old_string", "oldText")
            new_text = _string_from_map(raw_edit, "new_string", "newText")
            if old_text == "" and new_text == "":
                continue
            removed += count_content_lines(old_text)
            added += count_content_lines(new_text)
    if added == 0 and removed == 0:
        removed = count_content_lines(_string_from_map(value, "old_string", "oldText"))
        added = count_content_lines(_string_from_map(value, "new_string", "newText"))
    return added, removed


class SandboxFileProgress:
    """Track throttled write/edit statistics while tool arguments stream in."""

    def __init__(
        self,
        tool_name: str,
        *,
        min_interval: float = SANDBOX_PROGRESS_MIN_INTERVAL,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.tool_name = tool_name
        self.min_interval = min_interval
        self._clock = clock
        self._path_extractor: JSONFieldExtractor | None = None
        self._content_extractor: JSONFieldExtractor | None = None
        self._path = ""
        self._content_bytes = 0
        self._write_newlines = 0
        self._last_content_char = ""
        self._preview_parts: list[str] = []
        self._preview_newlines = 0
        self._preview_capped = False
        self._stable_preview = ""
        self._argument_parts: list[str] = []
        self._argument_bytes = 0
        self._added = 0
        self._removed = 0
        self._bytes = 0
        self._preview = ""

        self._last_path = ""
        self._last_added = 0
        self._last_removed = 0
        self._last_bytes = 0
        self._last_preview = ""
        self._last_emit = 0.0
        self._emitted = False

        self._last_parse_at = 0.0
        self._last_parse_len = 0

    def feed(self, delta: str) -> dict[str, Any] | None:
        if not delta:
            return None
        if self.tool_name == WRITE_SANDBOX_FILE_NAME:
            self._feed_write(delta)
        elif self.tool_name == EDIT_SANDBOX_FILE_NAME:
            self._feed_edit(delta)
        else:
            return None
        if not self._should_emit():
            return None
        self._mark_emitted()
        return self._payload()

    def _feed_write(self, delta: str) -> None:
        if self._path_extractor is None:
            self._path_extractor = JSONFieldExtractor("path")
        if self._content_extractor is None:
            self._content_extractor = JSONFieldExtractor("content")
        path_chunk = self._path_extractor.feed(delta)
        if path_chunk:
            self._path += path_chunk
        content_chunk = self._content_extractor.feed(delta)
        if content_chunk:
            self._content_bytes += len(content_chunk.encode("utf-8"))
            self._write_newlines += content_chunk.count("\n")
            self._last_content_char = content_chunk[-1]
            self._append_preview(content_chunk)
        self._added = self._write_newlines
        if self._content_bytes > 0 and self._last_content_char != "\n":
            self._added += 1
        self._removed = 0
        self._bytes = self._content_bytes
        if self._write_newlines < SANDBOX_FILE_PREVIEW_MAX_LINES:
            self._preview = "".join(self._preview_parts).removesuffix("\n")
        else:
            self._preview = self._stable_preview

    def _append_preview(self, chunk: str) -> None:
        if self._preview_capped:
            return
        needed = SANDBOX_FILE_PREVIEW_MAX_LINES - self._preview_newlines
        start = 0
        for _ in range(needed):
            newline = chunk.find("\n", start)
            if newline < 0:
                self._preview_parts.append(chunk)
                self._preview_newlines += chunk.count("\n")
                return
            start = newline + 1
        self._preview_parts.append(chunk[: start - 1])
        self._stable_preview = "".join(self._preview_parts)
        self._preview_capped = True

    def _feed_edit(self, delta: str) -> None:
        self._argument_parts.append(delta)
        self._argument_bytes += len(delta.encode("utf-8"))
        if self._path_extractor is None:
            self._path_extractor = JSONFieldExtractor("path")
        path_chunk = self._path_extractor.feed(delta)
        if path_chunk:
            self._path += path_chunk

        now = self._clock()
        if (
            self._last_parse_len > 0
            and self._argument_bytes - self._last_parse_len < 512
            and now - self._last_parse_at < self.min_interval
        ):
            return
        self._last_parse_at = now
        self._last_parse_len = self._argument_bytes
        obj = parse_partial_json("".join(self._argument_parts))
        if obj is None:
            return
        path = obj.get("path")
        if isinstance(path, str) and path and not self._path:
            self._path = path
        self._added, self._removed = edit_args_line_stats(obj)
        self._bytes = self._argument_bytes
        self._preview = ""

    def _should_emit(self) -> bool:
        if not self._path and self._added == 0 and self._removed == 0 and self._bytes == 0:
            return False
        path_changed = self._path != self._last_path
        lines_changed = self._added != self._last_added or self._removed != self._last_removed
        if not self._emitted or path_changed or lines_changed:
            return True
        if self._bytes == self._last_bytes and self._preview == self._last_preview:
            return False
        return self._clock() - self._last_emit >= self.min_interval

    def _mark_emitted(self) -> None:
        self._emitted = True
        self._last_path = self._path
        self._last_added = self._added
        self._last_removed = self._removed
        self._last_bytes = self._bytes
        self._last_preview = self._preview
        self._last_emit = self._clock()

    def _payload(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "added_lines": self._added,
            "removed_lines": self._removed,
            "bytes": self._bytes,
        }
        if self._path:
            result["path"] = self._path
        if self._preview:
            result["preview"] = self._preview
        return result
