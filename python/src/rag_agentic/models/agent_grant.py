"""Remembered agent approval grants and their run binding scope."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Mapping
from uuid import uuid4


GRANT_SCOPE_SESSION = "session"
GRANT_SCOPE_AUTOMATION = "automation"
GRANT_LAPSE_REVOKED = "revoked"
GRANT_LAPSE_EXPIRED = "expired"
GRANT_LAPSE_CHANGED = "changed"
GRANT_LAPSE_IDLE = "idle"
GRANT_IDLE_EXPIRY = timedelta(days=90)


@dataclass
class AgentGrant:
    id: str = ""
    tenant_id: int = 0
    user_id: str = ""
    scope: str = ""
    scope_id: str = ""
    grant_key: str = ""
    label: str = ""
    binding_hash: str = ""
    risk: str = "write"
    prompt_id: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    last_used_at: datetime | None = None
    expires_at: datetime | None = None
    revoked_at: datetime | None = None

    @staticmethod
    def table_name() -> str:
        return "agent_grants"

    def assign_id(self) -> None:
        if not self.id:
            self.id = str(uuid4())

    def active_at(self, now: datetime, binding_hash: str) -> bool:
        return self.lapse_at(now, binding_hash) == ""

    def lapse_at(self, now: datetime, binding_hash: str) -> str:
        if self.revoked_at is not None:
            return GRANT_LAPSE_REVOKED
        if self.expires_at is not None and now >= self.expires_at:
            return GRANT_LAPSE_EXPIRED
        if self.binding_hash != binding_hash:
            return GRANT_LAPSE_CHANGED
        if self.scope == GRANT_SCOPE_AUTOMATION:
            last_used = self.last_used_at or self.created_at
            if now - last_used >= GRANT_IDLE_EXPIRY:
                return GRANT_LAPSE_IDLE
        return ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "tenant_id": self.tenant_id,
            "scope": self.scope,
            "scope_id": self.scope_id,
            "grant_key": self.grant_key,
            "label": self.label,
            "risk": self.risk,
            "prompt_id": self.prompt_id,
            "created_at": _timestamp(self.created_at),
            "updated_at": _timestamp(self.updated_at),
        }
        for name in ("last_used_at", "expires_at", "revoked_at"):
            value = getattr(self, name)
            if value is not None:
                wire[name] = _timestamp(value)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AgentGrant:
        tenant_id = value.get("tenant_id", 0)
        if type(tenant_id) is not int or tenant_id < 0 or tenant_id > (1 << 64) - 1:
            raise ValueError("tenant_id must be a uint64")
        return cls(
            id=_string(value, "id"),
            tenant_id=tenant_id,
            user_id=_string(value, "user_id"),
            scope=_string(value, "scope"),
            scope_id=_string(value, "scope_id"),
            grant_key=_string(value, "grant_key"),
            label=_string(value, "label"),
            binding_hash=_string(value, "binding_hash"),
            risk=_string(value, "risk", default="write"),
            prompt_id=_string(value, "prompt_id"),
            created_at=_parse_timestamp(value.get("created_at")) or datetime.min.replace(tzinfo=timezone.utc),
            updated_at=_parse_timestamp(value.get("updated_at")) or datetime.min.replace(tzinfo=timezone.utc),
            last_used_at=_parse_timestamp(value.get("last_used_at")),
            expires_at=_parse_timestamp(value.get("expires_at")),
            revoked_at=_parse_timestamp(value.get("revoked_at")),
        )


@dataclass(frozen=True)
class GrantScope:
    scope: str
    scope_id: str
    binding_hash: str = ""


@dataclass(frozen=True)
class AutomationBinding:
    agent_id: str = ""
    tools: tuple[str, ...] = ()
    mcp_service_ids: tuple[str, ...] = ()
    system_prompt: str = ""
    owner_role: str = ""
    ceiling: str = ""

    def hash(self) -> str:
        """SHA-256 of Go-compatible, sorted, compact JSON binding fields."""
        wire = {
            "agent_id": self.agent_id,
            "tools": sorted(self.tools),
            "mcp_service_ids": sorted(self.mcp_service_ids),
            "system_prompt": self.system_prompt,
            "owner_role": self.owner_role,
            "ceiling": self.ceiling,
        }
        serialized = json.dumps(wire, ensure_ascii=False, separators=(",", ":"))
        serialized = (
            serialized.replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
            .replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029")
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


_run_scope: ContextVar[GrantScope | None] = ContextVar("agent_grant_scope", default=None)
_standing_scope: ContextVar[GrantScope | None] = ContextVar("agent_standing_grant_scope", default=None)


@contextmanager
def grant_scopes(
    run: GrantScope | None = None,
    standing: GrantScope | None = None,
) -> Iterator[None]:
    run_token = _run_scope.set(run)
    standing_token = _standing_scope.set(standing)
    try:
        yield
    finally:
        _standing_scope.reset(standing_token)
        _run_scope.reset(run_token)


def current_grant_scope() -> GrantScope | None:
    return _run_scope.get()


def current_standing_grant_scope() -> GrantScope | None:
    return _standing_scope.get()


def _timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat().replace("+00:00", "Z")


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    return datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)


def _string(value: Mapping[str, Any], name: str, default: str = "") -> str:
    item = value.get(name, default)
    if not isinstance(item, str):
        raise ValueError(f"{name} must be a string")
    return item
