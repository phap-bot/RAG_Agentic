"""Risk classification and workspace overlays for MCP tool approvals."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Protocol

from rag_agentic.agent.policy import (
    RISK_READ,
    RISK_WRITE,
    Action,
    risk_above,
    valid_risk,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MCPToolAnnotations:
    read_only_hint: bool | None = None
    destructive_hint: bool | None = None


@dataclass(frozen=True)
class MCPTool:
    name: str
    annotations: MCPToolAnnotations | None = None

    def declares_read_only(self) -> bool:
        return self.annotations is not None and self.annotations.read_only_hint is True


@dataclass
class MCPToolPolicy:
    tenant_id: int = 0
    service_id: str = ""
    tool_name: str = ""
    require_approval: bool = False
    enabled: bool = True
    risk: str = ""
    observed_risk: str = ""


class MCPToolChecker(Protocol):
    def is_required(self, tenant_id: int, service_id: str, tool_name: str) -> bool: ...
    def is_enabled(self, tenant_id: int, service_id: str, tool_name: str) -> bool: ...


def declared_risk(tool: MCPTool | None) -> str:
    """Only the service's positive read-only hint lowers default write risk."""
    return RISK_READ if tool is not None and tool.declares_read_only() else RISK_WRITE


def tool_risk(row: MCPToolPolicy | None, declared: str) -> str:
    """Explicit workspace risk wins; observed service risk cannot self-lower."""
    if row is None:
        return declared
    if valid_risk(row.risk):
        return row.risk
    return row.observed_risk if risk_above(row.observed_risk, declared) else declared


def pending_downgrade(row: MCPToolPolicy | None, declared: str) -> bool:
    """A service's lower declaration waits for the workspace to accept it."""
    return row is not None and not valid_risk(row.risk) and risk_above(row.observed_risk, declared)


class MCPApprovalPolicy:
    """Read policy state and derive the risk/action for an MCP tool."""

    def __init__(self, checker: MCPToolChecker | None, *, fail_close: bool | None = None) -> None:
        self.checker = checker
        self.fail_close = (
            not os.getenv("WEKNORA_AGENT_TOOL_APPROVAL_FAIL_OPEN", "").strip().lower() == "true"
            if fail_close is None else fail_close
        )

    def is_enabled(self, tenant_id: int, service_id: str, tool_name: str) -> bool:
        if self.checker is None:
            return True
        if tenant_id == 0 or not service_id or not tool_name:
            return False
        return self.checker.is_enabled(tenant_id, service_id, tool_name)

    def action(self, tenant_id: int, service_id: str, tool: MCPTool | None) -> Action:
        declared = declared_risk(tool)
        if (
            self.checker is None or tenant_id == 0 or not service_id
            or tool is None or not tool.name
        ):
            return Action(declared)

        policy_reader = getattr(self.checker, "policy", None)
        if not callable(policy_reader):
            return Action(RISK_WRITE, always=self._required(tenant_id, service_id, tool.name))
        try:
            row = policy_reader(tenant_id, service_id, tool.name)
        except Exception as exc:
            return self._failed_action(exc)

        if row is None or risk_above(declared, row.observed_risk):
            observe = getattr(self.checker, "observe_risk", None)
            if callable(observe):
                try:
                    observe(tenant_id, service_id, tool.name, declared)
                except Exception:
                    logger.warning("record declared risk of MCP tool %s", tool.name, exc_info=True)
        return Action(
            tool_risk(row, declared),
            always=row is not None and row.require_approval,
        )

    def tool_risks(
        self, tenant_id: int, service_id: str, tools: list[MCPTool | None],
    ) -> dict[str, str]:
        """Compute a service's risks from one optional bulk policy read."""
        rows: dict[str, MCPToolPolicy] = {}
        lister = getattr(self.checker, "list_by_service", None)
        if self.checker is not None and tenant_id and service_id and callable(lister):
            for row in lister(tenant_id, service_id):
                if row is not None and row.tenant_id == tenant_id and row.service_id == service_id:
                    rows[row.tool_name] = row
        return {
            tool.name: tool_risk(rows.get(tool.name), declared_risk(tool))
            for tool in tools if tool is not None
        }

    def _required(self, tenant_id: int, service_id: str, tool_name: str) -> bool:
        try:
            return self.checker.is_required(tenant_id, service_id, tool_name)
        except Exception as exc:
            return self._failed_action(exc).always

    def _failed_action(self, error: Exception) -> Action:
        if self.fail_close:
            logger.warning("MCP tool approval check failed; requiring approval: %s", error)
            return Action(RISK_WRITE, always=True)
        logger.warning("MCP tool approval check failed; allowing legacy policy: %s", error)
        return Action(RISK_WRITE)
