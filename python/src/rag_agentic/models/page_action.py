"""Contracts for bounded browser actions requested by an agent run."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

PAGE_ACTION_READ = "read"
PAGE_ACTION_FILL = "fill"
PAGE_ACTION_NAVIGATE = "navigate"
PAGE_ACTION_SELECT = "select"
PAGE_EDIT_REPLACE = "replace"
PAGE_EDIT_INSERT_BEFORE = "insert_before"
PAGE_EDIT_INSERT_AFTER = "insert_after"
PAGE_EDIT_REPLACE_SELECTION = "replace_selection"
PAGE_EDIT_APPEND = "append"

PAGE_READ_MAX_LINE_COUNT = 400
PAGE_FILL_MAX_CHANGES = 20
PAGE_FILL_MAX_EDITS = 50
PAGE_FILL_MAX_OPTIONS = 50
PAGE_FILL_MAX_TEXT_RUNES = 50_000
PAGE_FILL_MAX_TOTAL_RUNES = 100_000
PAGE_SNAPSHOT_MAX_RUNES = 60_000
PAGE_ACTION_MAX_LABEL_RUNES = 200
PAGE_ACTION_MAX_DETAIL_RUNES = 2_000
PAGE_ACTION_MAX_RESPONSE = 512 << 10
_PAGE_REF = re.compile(r"^e[1-9][0-9]{0,6}$")


def _string(wire: Mapping[str, Any], key: str, default: str = "") -> str:
    value = wire.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


@dataclass
class PageTextEdit:
    op: str
    text: str
    old_text: str = ""
    anchor: str = ""

    def to_wire(self) -> dict[str, str]:
        wire = {"op": self.op, "text": self.text}
        if self.old_text:
            wire["old_text"] = self.old_text
        if self.anchor:
            wire["anchor"] = self.anchor
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageTextEdit:
        return cls(_string(wire, "op"), _string(wire, "text"), _string(wire, "old_text"), _string(wire, "anchor"))


@dataclass
class PageFillChange:
    ref: str
    value: Any = None
    edits: list[PageTextEdit] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"ref": self.ref}
        if self.value is not None:
            wire["value"] = self.value
        if self.edits:
            wire["edits"] = [edit.to_wire() for edit in self.edits]
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageFillChange:
        edits = wire.get("edits", [])
        if not isinstance(edits, list) or any(not isinstance(item, Mapping) for item in edits):
            raise ValueError("edits must be a list of objects")
        return cls(_string(wire, "ref"), wire.get("value"), [PageTextEdit.from_wire(item) for item in edits])


@dataclass
class PageNavigateTarget:
    page: str
    knowledge_base_id: str = ""
    knowledge_id: str = ""
    wiki_slug: str = ""
    agent_id: str = ""
    automation_id: str = ""
    section: str = ""
    panel: str = ""
    model_id: str = ""
    mcp_service_id: str = ""

    def to_wire(self) -> dict[str, str]:
        names = ("knowledge_base_id", "knowledge_id", "wiki_slug", "agent_id", "automation_id", "section", "panel", "model_id", "mcp_service_id")
        return {"page": self.page, **{name: getattr(self, name) for name in names if getattr(self, name)}}

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageNavigateTarget:
        names = ("page", "knowledge_base_id", "knowledge_id", "wiki_slug", "agent_id", "automation_id", "section", "panel", "model_id", "mcp_service_id")
        return cls(**{name: _string(wire, name) for name in names})


@dataclass
class PageActionPromptRequest:
    action: str
    ref: str = ""
    start_line: int = 0
    line_count: int = 0
    changes: list[PageFillChange] = field(default_factory=list)
    target: PageNavigateTarget | None = None

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"action": self.action}
        if self.ref:
            wire["ref"] = self.ref
        if self.start_line:
            wire["start_line"] = self.start_line
        if self.line_count:
            wire["line_count"] = self.line_count
        if self.changes:
            wire["changes"] = [change.to_wire() for change in self.changes]
        if self.target:
            wire["target"] = self.target.to_wire()
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageActionPromptRequest:
        changes, target = wire.get("changes", []), wire.get("target")
        if not isinstance(changes, list) or any(not isinstance(item, Mapping) for item in changes):
            raise ValueError("changes must be a list of objects")
        if target is not None and not isinstance(target, Mapping):
            raise ValueError("target must be an object")
        start, count = wire.get("start_line", 0), wire.get("line_count", 0)
        if type(start) is not int or type(count) is not int:
            raise ValueError("line values must be integers")
        return cls(_string(wire, "action"), _string(wire, "ref"), start, count,
                   [PageFillChange.from_wire(item) for item in changes],
                   PageNavigateTarget.from_wire(target) if target is not None else None)

    def validate(self) -> None:
        self.ref = self.ref.strip()
        if self.action == PAGE_ACTION_READ:
            if self.changes or self.target:
                raise ValueError("a read takes no changes or target")
            if self.ref and not _PAGE_REF.fullmatch(self.ref):
                raise ValueError(f"ref {self.ref!r} is not a field reference like e12")
            if not self.ref and (self.start_line or self.line_count):
                raise ValueError("start_line and line_count need a ref")
            if self.start_line < 0 or self.line_count < 0 or self.line_count > PAGE_READ_MAX_LINE_COUNT:
                raise ValueError(f"start_line must be positive and line_count at most {PAGE_READ_MAX_LINE_COUNT}")
        elif self.action == PAGE_ACTION_FILL:
            if self.ref or self.start_line or self.line_count or self.target:
                raise ValueError("a fill takes only changes")
            _validate_changes(self.changes)
        elif self.action == PAGE_ACTION_NAVIGATE:
            if self.ref or self.start_line or self.line_count or self.changes:
                raise ValueError("a navigate takes only a target")
            if self.target is None or not self.target.page:
                raise ValueError("a navigate needs a target page")
        elif self.action == PAGE_ACTION_SELECT:
            if self.changes or self.target or self.start_line or self.line_count:
                raise ValueError("a select takes only a ref")
            if not _PAGE_REF.fullmatch(self.ref):
                raise ValueError(f"ref {self.ref!r} is not a reference like e12")
        else:
            raise ValueError(f"unknown page action {self.action!r}")

    def validate_answer(self, answer: PageActionPromptResponse) -> None:
        if len(answer.error) > PAGE_ACTION_MAX_DETAIL_RUNES or len(answer.location) > PAGE_ACTION_MAX_DETAIL_RUNES:
            raise ValueError("error or location is too long")
        if answer.declined:
            if answer.snapshot or answer.applied or answer.stayed or answer.return_path:
                raise ValueError("a declined action carries no result")
            return
        if len(answer.snapshot) > PAGE_SNAPSHOT_MAX_RUNES:
            raise ValueError(f"snapshot exceeds {PAGE_SNAPSHOT_MAX_RUNES} characters")
        if self.action != PAGE_ACTION_NAVIGATE and (answer.stayed or answer.return_path):
            raise ValueError("only a navigate stays or returns")
        if self.action == PAGE_ACTION_NAVIGATE:
            if answer.applied:
                raise ValueError("a navigate applies nothing")
            if answer.stayed and (answer.snapshot or answer.return_path):
                raise ValueError("a navigate that stayed carries no result")
            if answer.return_path and not is_app_path(answer.return_path):
                raise ValueError("return_path must be an in-app path")
        elif self.action in (PAGE_ACTION_READ, PAGE_ACTION_SELECT):
            if answer.applied:
                raise ValueError("this action applies nothing")
        else:
            if answer.snapshot:
                raise ValueError("a fill returns no snapshot")
            if answer.error and answer.applied:
                raise ValueError("a failed fill applies nothing")
            if len(answer.applied) > len(self.changes):
                raise ValueError("more fields applied than requested")
            for item in answer.applied:
                if not _PAGE_REF.fullmatch(item.ref) or len(item.label) > PAGE_ACTION_MAX_LABEL_RUNES or len(item.summary) > PAGE_ACTION_MAX_DETAIL_RUNES:
                    raise ValueError("invalid applied field")


@dataclass
class PageFillApplied:
    ref: str
    label: str = ""
    summary: str = ""

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageFillApplied:
        if wire.keys() - {"ref", "label", "summary"}:
            raise ValueError("unknown applied field")
        return cls(_string(wire, "ref"), _string(wire, "label"), _string(wire, "summary"))

    def to_wire(self) -> dict[str, str]:
        return {key: value for key, value in (("ref", self.ref), ("label", self.label), ("summary", self.summary)) if value}


@dataclass
class PageActionPromptResponse:
    declined: bool = False
    error: str = ""
    location: str = ""
    snapshot: str = ""
    applied: list[PageFillApplied] = field(default_factory=list)
    stayed: bool = False
    return_path: str = ""

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> PageActionPromptResponse:
        if wire.keys() - {"declined", "error", "location", "snapshot", "applied", "stayed", "return_path"}:
            raise ValueError(f"unknown response field {sorted(wire.keys() - {'declined', 'error', 'location', 'snapshot', 'applied', 'stayed', 'return_path'})[0]!r}")
        declined, stayed = wire.get("declined", False), wire.get("stayed", False)
        if type(declined) is not bool or type(stayed) is not bool:
            raise ValueError("declined and stayed must be booleans")
        applied = wire.get("applied", [])
        if not isinstance(applied, list) or any(not isinstance(item, Mapping) for item in applied):
            raise ValueError("applied must be a list of objects")
        return cls(declined, _string(wire, "error"), _string(wire, "location"), _string(wire, "snapshot"),
                   [PageFillApplied.from_wire(item) for item in applied], stayed, _string(wire, "return_path"))

    def to_wire(self) -> dict[str, Any]:
        wire = {key: value for key, value in (("declined", self.declined), ("error", self.error), ("location", self.location),
                ("snapshot", self.snapshot), ("stayed", self.stayed), ("return_path", self.return_path)) if value}
        if self.applied:
            wire["applied"] = [item.to_wire() for item in self.applied]
        return wire


def validate_page_action_response(request: Any, response: Any) -> None:
    try:
        encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("unreadable page action response") from exc
    if len(encoded) > PAGE_ACTION_MAX_RESPONSE:
        raise ValueError(f"response exceeds {PAGE_ACTION_MAX_RESPONSE} bytes")
    if not isinstance(request, Mapping):
        raise ValueError("unreadable page action")
    question = PageActionPromptRequest.from_wire(request)
    if not isinstance(response, Mapping):
        raise ValueError("page response must be an object")
    question.validate_answer(PageActionPromptResponse.from_wire(response))


def is_app_path(path: str) -> bool:
    return path.startswith("/") and not path.startswith("//") and "\\" not in path and len(path) <= PAGE_ACTION_MAX_DETAIL_RUNES and not any(c in path for c in "\r\n")


def _validate_changes(changes: list[PageFillChange]) -> None:
    if not changes:
        raise ValueError("changes is empty")
    if len(changes) > PAGE_FILL_MAX_CHANGES:
        raise ValueError(f"at most {PAGE_FILL_MAX_CHANGES} changes per call")
    seen: set[str] = set()
    total = 0
    for index, change in enumerate(changes):
        change.ref = change.ref.strip()
        if not _PAGE_REF.fullmatch(change.ref):
            raise ValueError(f"change {index}: ref {change.ref!r} is not a field reference like e12")
        if change.ref in seen:
            raise ValueError(f"change {index}: {change.ref} is changed twice; put all its edits in one change")
        seen.add(change.ref)
        has_value = change.value is not None
        if has_value == bool(change.edits):
            raise ValueError(f"change {index}: give either value or edits")
        if has_value:
            value = change.value
            if isinstance(value, str):
                texts = [value]
            elif isinstance(value, (int, float, bool)):
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValueError(f"change {index}: value must be text, a number, true/false or a list of option labels")
                texts = []
            elif isinstance(value, list):
                if len(value) > PAGE_FILL_MAX_OPTIONS or any(not isinstance(item, str) or len(item) > PAGE_ACTION_MAX_LABEL_RUNES for item in value):
                    raise ValueError(f"change {index}: a list value holds option labels of at most {PAGE_ACTION_MAX_LABEL_RUNES} characters")
                texts = []
            else:
                raise ValueError(f"change {index}: value must be text, a number, true/false or a list of option labels")
            if any(len(text) > PAGE_FILL_MAX_TEXT_RUNES for text in texts):
                raise ValueError(f"change {index}: a text exceeds {PAGE_FILL_MAX_TEXT_RUNES} characters")
            total += sum(map(len, texts))
        else:
            if len(change.edits) > PAGE_FILL_MAX_EDITS:
                raise ValueError(f"change {index}: at most {PAGE_FILL_MAX_EDITS} edits")
            for edit_index, edit in enumerate(change.edits):
                _validate_edit(edit, index, edit_index)
                texts = (edit.old_text, edit.anchor, edit.text)
                if any(len(text) > PAGE_FILL_MAX_TEXT_RUNES for text in texts):
                    raise ValueError(f"change {index}, edit {edit_index}: a text exceeds {PAGE_FILL_MAX_TEXT_RUNES} characters")
                total += sum(map(len, texts))
        if total > PAGE_FILL_MAX_TOTAL_RUNES:
            raise ValueError(f"the changes exceed {PAGE_FILL_MAX_TOTAL_RUNES} characters in total; split them into several calls")


def _validate_edit(edit: PageTextEdit, change_index: int, edit_index: int) -> None:
    if edit.op == PAGE_EDIT_REPLACE:
        valid = bool(edit.old_text) and not edit.anchor
    elif edit.op in (PAGE_EDIT_INSERT_BEFORE, PAGE_EDIT_INSERT_AFTER):
        valid = bool(edit.anchor) and not edit.old_text and bool(edit.text)
    elif edit.op in (PAGE_EDIT_REPLACE_SELECTION, PAGE_EDIT_APPEND):
        valid = not edit.old_text and not edit.anchor and (edit.op != PAGE_EDIT_APPEND or bool(edit.text))
    else:
        raise ValueError(f"change {change_index}, edit {edit_index}: unknown op {edit.op!r}")
    if not valid:
        if edit.op == PAGE_EDIT_APPEND and not edit.text:
            raise ValueError(f"change {change_index}, edit {edit_index}: append needs text")
        raise ValueError(f"change {change_index}, edit {edit_index}: invalid arguments for {edit.op}")
