"""Carry sandbox file paths through agent history compaction."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Iterable

from rag_agentic.agent.compaction_transcript import message_text
from rag_agentic.application.search_text import _trim_go_space
from rag_agentic.models.api import Message


READ_FILES_TAG = "read-files"
MODIFIED_FILES_TAG = "modified-files"
MAX_TRACKED_FILE_PATHS = 50

_WRITE_TOOL = "write_sandbox_file"
_EDIT_TOOL = "edit_sandbox_file"
_READ_TOOLS = {"read_file", "read_sandbox_file"}


def _append_unique(paths: list[str], path: str) -> None:
    path = _trim_go_space(path)
    if not path or path in paths:
        return
    if len(paths) >= MAX_TRACKED_FILE_PATHS:
        del paths[: len(paths) - MAX_TRACKED_FILE_PATHS + 1]
    paths.append(path)


@dataclass
class FileOps:
    """Ordered sets of paths read, written, and edited during a session."""

    read: list[str] = field(default_factory=list)
    written: list[str] = field(default_factory=list)
    edited: list[str] = field(default_factory=list)

    def inherit(self, content: str) -> None:
        inherited_read, inherited_modified = parse_file_ops_block(content)
        for path in inherited_read:
            _append_unique(self.read, path)
        for path in inherited_modified:
            _append_unique(self.written, path)

    def resolve(self) -> tuple[list[str], list[str]]:
        modified: list[str] = []
        for path in (*self.written, *self.edited):
            _append_unique(modified, path)
        read = [path for path in self.read if path not in modified]
        return read, modified

    def format(self) -> str:
        read, modified = self.resolve()
        if not read and not modified:
            return ""
        sections = []
        if read:
            paths_text = "\n".join(read)
            sections.append(f"<{READ_FILES_TAG}>\n{paths_text}\n</{READ_FILES_TAG}>")
        if modified:
            paths_text = "\n".join(modified)
            sections.append(
                f"<{MODIFIED_FILES_TAG}>\n{paths_text}\n</{MODIFIED_FILES_TAG}>"
            )
        return "\n\n" + "\n\n".join(sections)


def extract_file_ops(previous_summary: str, *groups: Iterable[Message]) -> FileOps:
    """Collect paths from prior summary metadata and summarized messages."""
    ops = FileOps()
    ops.inherit(previous_summary)
    for group in groups:
        for message in group:
            ops.inherit(message_text(message))
            for call in message.tool_calls:
                path = _tool_call_path(call.function.arguments)
                if not path:
                    continue
                if call.function.name == _WRITE_TOOL:
                    _append_unique(ops.written, path)
                elif call.function.name == _EDIT_TOOL:
                    _append_unique(ops.edited, path)
                elif call.function.name in _READ_TOOLS:
                    _append_unique(ops.read, path)
    return ops


def _tool_call_path(arguments: str) -> str:
    try:
        decoded = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(decoded, dict) or not isinstance(decoded.get("path"), str):
        return ""
    return _trim_go_space(decoded["path"])


def parse_file_ops_block(content: str) -> tuple[list[str], list[str]]:
    return parse_tagged(content, READ_FILES_TAG), parse_tagged(
        content, MODIFIED_FILES_TAG
    )


def parse_tagged(content: str, tag: str) -> list[str]:
    opening, closing = f"<{tag}>", f"</{tag}>"
    start = content.find(opening)
    if start < 0:
        return []
    start += len(opening)
    end = content.find(closing, start)
    if end < 0:
        return []
    paths: list[str] = []
    for line in content[start:end].split("\n"):
        _append_unique(paths, line)
    return paths
