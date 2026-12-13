"""Wire contracts for agent tool approvals and MCP OAuth prompts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class ToolApprovalPromptRequest:
    service_id: str = ""
    service_name: str = ""
    mcp_tool_name: str = ""
    registered_tool_name: str = ""
    description: str = ""
    args: Any = None
    grant: str = ""
    grant_scope: str = ""
    grant_lapsed: str = ""
    grant_risk: str = ""
    grant_label: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "service_id": self.service_id,
            "service_name": self.service_name,
            "mcp_tool_name": self.mcp_tool_name,
            "registered_tool_name": self.registered_tool_name,
        }
        for name in ("description", "args", "grant", "grant_scope", "grant_lapsed", "grant_risk", "grant_label"):
            value = getattr(self, name)
            if value not in (None, ""):
                wire[name] = value
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> ToolApprovalPromptRequest:
        return cls(
            service_id=_string(value, "service_id"),
            service_name=_string(value, "service_name"),
            mcp_tool_name=_string(value, "mcp_tool_name"),
            registered_tool_name=_string(value, "registered_tool_name"),
            description=_string(value, "description"),
            args=value.get("args"),
            grant=_string(value, "grant"),
            grant_scope=_string(value, "grant_scope"),
            grant_lapsed=_string(value, "grant_lapsed"),
            grant_risk=_string(value, "grant_risk"),
            grant_label=_string(value, "grant_label"),
        )


@dataclass(frozen=True)
class ToolApprovalPromptResponse:
    approved: bool
    modified_args: dict[str, Any] | None = None
    reason: str = ""
    allow_in_session: bool = False
    scope: str = ""
    access: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"approved": self.approved}
        if self.modified_args is not None:
            wire["modified_args"] = dict(self.modified_args)
        for name in ("reason", "scope", "access"):
            value = getattr(self, name)
            if value:
                wire[name] = value
        if self.allow_in_session:
            wire["allow_in_session"] = True
        return wire


@dataclass(frozen=True)
class MCPOAuthPromptRequest:
    service_id: str
    service_name: str
    mcp_tool_name: str = ""

    def to_wire(self) -> dict[str, str]:
        wire = {"service_id": self.service_id, "service_name": self.service_name}
        if self.mcp_tool_name:
            wire["mcp_tool_name"] = self.mcp_tool_name
        return wire


@dataclass(frozen=True)
class MCPOAuthPromptResponse:
    authorized: bool = False
    reason: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"authorized": self.authorized}
        if self.reason:
            wire["reason"] = self.reason
        return wire


def validate_tool_approval_response(request: Any, response: Any) -> None:
    """Strictly validate an approval, including grant and edited-argument fences."""
    if not isinstance(response, Mapping):
        raise ValueError("approval response must be a JSON object")
    allowed = {"approved", "modified_args", "reason", "allow_in_session", "scope", "access"}
    unknown = response.keys() - allowed
    if unknown:
        raise ValueError(f"unknown approval response field: {sorted(unknown)[0]}")
    if "approved" not in response or type(response["approved"]) is not bool:
        raise ValueError('"approved" is required and must be boolean')
    for name in ("reason", "scope", "access"):
        if name in response and not isinstance(response[name], str):
            raise ValueError(f"{name} must be a string")
    allow = response.get("allow_in_session", False)
    if type(allow) is not bool:
        raise ValueError("allow_in_session must be boolean")
    if allow:
        if not response["approved"]:
            raise ValueError("allow_in_session is only allowed on approval")
        if not isinstance(request, Mapping):
            raise ValueError("this call cannot be allowed for the rest of the session")
        try:
            request_contract = ToolApprovalPromptRequest.from_wire(request)
        except (TypeError, ValueError) as exc:
            raise ValueError("this call cannot be allowed for the rest of the session") from exc
        if not request_contract.grant or not request_contract.grant_scope:
            raise ValueError("this call cannot be allowed for the rest of the session")
    if "modified_args" in response:
        if not response["approved"]:
            raise ValueError("modified_args is only allowed on approval")
        if not isinstance(response["modified_args"], Mapping):
            raise ValueError("modified_args must be a non-null JSON object")


def validate_mcp_oauth_response(_request: Any, response: Any) -> None:
    """Mirror Go's permissive unknown-field OAuth response decoder."""
    if not isinstance(response, Mapping):
        raise ValueError("OAuth response must be a JSON object")
    if "authorized" in response and type(response["authorized"]) is not bool:
        raise ValueError("authorized must be boolean")
    if "reason" in response and not isinstance(response["reason"], str):
        raise ValueError("reason must be a string")


def _string(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name, "")
    if not isinstance(item, str):
        raise ValueError(f"{name} must be a string")
    return item
