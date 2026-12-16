"""Response projection contracts for the agent operation catalog.

Ported from Tencent/WeKnora's ``internal/agent/operations/spec.go`` and
``projection.go``; see the repository LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass
class Field:
    """One explicitly allow-listed value in an operation response."""

    source: str
    as_name: str = ""
    map_key: str = ""
    max_runes: int = 0
    items: list[Field] = field(default_factory=list)

    @property
    def output_key(self) -> str:
        if self.as_name:
            return self.as_name
        return self.source.rsplit(".", 1)[-1]


@dataclass
class Result:
    """Declared response root, list shape, and model-visible fields."""

    root: str = ""
    list_result: bool = False
    fields: list[Field] = field(default_factory=list)
    meta: list[Field] = field(default_factory=list)
    max_items: int = 0


@dataclass
class Projected:
    """The model-visible portion of an API response."""

    data: Any = None
    meta: Mapping[str, Any] | None = None
    truncated: bool = False

    def label(self, key: str) -> str:
        if not isinstance(self.data, dict):
            return ""
        value = self.data.get(key)
        return value.strip() if isinstance(value, str) else ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"data": self.data}
        if self.meta:
            wire["meta"] = dict(self.meta)
        if self.truncated:
            wire["truncated"] = True
        return wire
