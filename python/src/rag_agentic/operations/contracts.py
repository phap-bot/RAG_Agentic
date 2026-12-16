"""Operation, request, and response contracts for the agent catalog.

Ported from Tencent/WeKnora's ``internal/agent/operations/spec.go`` and
``projection.go``; see the repository LICENSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


RISK_READ = "read"
RISK_PROBE = "probe"
RISK_WRITE = "write"
RISK_DESTRUCTIVE = "destructive"


@dataclass
class Param:
    """One model-facing request parameter and its validation constraints."""

    name: str
    location: str
    type: str
    key: str = ""
    required: bool = False
    allow_empty: bool = False
    description: str = ""
    enum: list[str] = field(default_factory=list)
    minimum: int = 0
    maximum: int = 0
    max_items: int = 0
    max_bytes: int = 0

    @property
    def wire_key(self) -> str:
        return self.key or self.name


@dataclass
class Operation:
    """HTTP operation definition used to validate and build a request."""

    id: str
    method: str
    route: str
    params: list[Param] = field(default_factory=list)
    summary: str = ""
    description: str = ""
    risk: str = RISK_READ
    result: Result | None = None
    target: Target | None = None
    label_param: str = ""
    role: str = ""
    system_admin: bool = False
    always_confirm: bool = False

    def param(self, name: str) -> Param | None:
        return next((param for param in self.params if param.name == name), None)

    @property
    def has_body(self) -> bool:
        return any(param.location == "body" for param in self.params)

    @property
    def domain(self) -> str:
        return self.id.partition(".")[0]


@dataclass
class ItemTarget:
    """Read operation used to name each member of a batch mutation."""

    param: str
    operation: str
    as_name: str
    label: str


@dataclass
class Target:
    """Read operation that describes a mutation's subject for approval."""

    operation: str
    label: str
    items: ItemTarget | None = None
    require_complete: bool = False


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
