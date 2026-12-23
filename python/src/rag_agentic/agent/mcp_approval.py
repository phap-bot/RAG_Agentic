"""Bind MCP calls to the durable per-turn approval gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from rag_agentic.agent.approval_gate import ApprovalGate, PendingApprovalRequest
from rag_agentic.agent.mcp_catalog import (
    MCPCallAuthorizationDecision,
    MCPDirectoryTool,
    MCPRequestScope,
)
from rag_agentic.agent.mcp_risk import MCPTool
from rag_agentic.agent.policy import Verdict
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.agent.suspend import RUN_SNAPSHOT_VERSION
from rag_agentic.models.agent_prompt import (
    AgentPrompt,
    PROMPT_ANSWERED,
    PROMPT_KIND_TOOL_APPROVAL,
)


@dataclass(frozen=True)
class MCPApprovalContext:
    """Host supplied identity and event capabilities for one active run."""

    gate: ApprovalGate
    emit: Callable[[dict[str, Any]], None] | None
    assistant_message_id: str = ""
    request_id: str = ""
    run_mode: str = "interactive"
    answered_prompt: AgentPrompt | None = None


class ApprovalGateMCPAuthorizer:
    """Apply MCP risk policy and request or resume human approval for a call."""

    def __init__(self, context: MCPApprovalContext) -> None:
        self.context = context

    def is_resuming(
        self,
        scope: MCPRequestScope,
        _target: MCPDirectoryTool,
        call_context: ToolCallContext,
    ) -> bool:
        """Keep an answered parent approval on its original consume/resume path."""
        prompt = self.context.answered_prompt
        return bool(
            prompt is not None
            and prompt.kind == PROMPT_KIND_TOOL_APPROVAL
            and prompt.status == PROMPT_ANSWERED
            and prompt.tenant_id == scope.tenant_id
            and prompt.user_id == scope.principal
            and prompt.session_id == call_context.session_id
            and prompt.assistant_message_id == call_context.message_id
            and prompt.tool_call_id == call_context.tool_call_id
        )

    def authorize(
        self,
        scope: MCPRequestScope,
        target: MCPDirectoryTool,
        arguments: Mapping[str, Any],
        call_context: ToolCallContext,
    ) -> MCPCallAuthorizationDecision:
        context = self.context
        gate = context.gate
        tool = MCPTool(
            target.definition.name,
            target.definition.annotations,
        )
        verdict = gate.verdict(
            scope.access_level,
            scope.tenant_id,
            target.service.id,
            tool,
        )
        if verdict is Verdict.DENY:
            return MCPCallAuthorizationDecision(
                reason="MCP tool is not allowed at the current access level"
            )
        if verdict is Verdict.ALLOW:
            return MCPCallAuthorizationDecision(approved=True)

        prompt = context.answered_prompt
        resumed = prompt is not None and prompt.kind == PROMPT_KIND_TOOL_APPROVAL
        if resumed:
            decision = gate.resume_decision(prompt, context.emit)
        else:
            snapshot = call_context.snapshot_bytes
            request = PendingApprovalRequest(
                tenant_id=scope.tenant_id,
                user_id=scope.principal,
                session_id=call_context.session_id,
                assistant_message_id=context.assistant_message_id or call_context.message_id,
                request_id=context.request_id,
                tool_call_id=call_context.tool_call_id,
                emit=context.emit,
                service_id=target.service.id,
                service_name=target.service.name,
                mcp_tool_name=target.definition.name,
                registered_tool_name="call_mcp_tool",
                description=target.definition.description or f"Call {target.definition.name}",
                args=dict(arguments),
                snapshot=snapshot,
                snapshot_version=RUN_SNAPSHOT_VERSION if snapshot is not None else 0,
                run_mode=context.run_mode,
                cancellation_event=call_context.approval_event(),
            )
            try:
                decision = gate.request_and_wait(request)
            except Exception as exc:
                return MCPCallAuthorizationDecision(
                    reason=f"could not ask for MCP tool approval: {exc}"
                )

        if decision.suspended is not None:
            return MCPCallAuthorizationDecision(
                reason="waiting for the user to approve this MCP tool",
                suspend=decision.suspended,
            )
        if not decision.approved:
            return MCPCallAuthorizationDecision(
                reason=decision.reason or "the user did not approve this MCP tool"
            )
        return MCPCallAuthorizationDecision(
            approved=True,
            arguments=decision.modified_args,
            pending_id=decision.pending_id,
        )

    def mark_executed(self, pending_id: str) -> None:
        self.context.gate.mark_executed(pending_id)
