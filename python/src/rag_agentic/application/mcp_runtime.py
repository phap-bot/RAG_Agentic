"""Compose request-scoped MCP capabilities for the Python agent runtime."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from rag_agentic.agent.mcp_approval import ApprovalGateMCPAuthorizer, MCPApprovalContext
from rag_agentic.agent.mcp_catalog import (
    MCPCallAuthorizer,
    MCPCallGuard,
    MCPDirectoryAdapter,
    MCPPolicyAdapter,
    MCPRequestScope,
    MCPService,
    MCPCatalog,
)
from rag_agentic.agent.mcp_client import MCPConnectionProvider, SDKMCPDirectoryAdapter
from rag_agentic.agent.round_runner import ToolCallContext


def create_mcp_runtime_tools(
    scope: MCPRequestScope,
    authorized_services: Sequence[MCPService | None],
    connection_provider: MCPConnectionProvider,
    *,
    scope_provider: Callable[[ToolCallContext | None], MCPRequestScope] | None = None,
    directory_adapter: MCPDirectoryAdapter | None = None,
    policy: MCPPolicyAdapter | None = None,
    approval_context: MCPApprovalContext | None = None,
    call_guard: MCPCallGuard | None = None,
    output_budget: int = 24_000,
) -> MCPCatalog:
    """Build the MCP tool set that ``AgentLoop.run_turn(runtime_tool_sets=...)`` consumes.

    ``authorized_services`` must already be filtered by the host's tenant and
    built-in-service access checks. The connection provider must resolve each
    secret-bearing connection under the current scope on every network action.
    When supplied, ``approval_context`` binds MCP policy decisions to this run's
    durable prompt gate; write-capable calls fail closed without that gate.
    ``call_guard`` can fence an already coordinated native MCP operation before
    this runtime opens another approval or contacts the upstream server.
    """
    adapter = directory_adapter or SDKMCPDirectoryAdapter(connection_provider)
    authorizer: MCPCallAuthorizer | None = (
        ApprovalGateMCPAuthorizer(approval_context)
        if approval_context is not None
        else None
    )
    return MCPCatalog(
        scope,
        authorized_services,
        adapter,
        scope_provider=scope_provider,
        policy=policy,
        call_authorizer=authorizer,
        call_guard=call_guard,
        output_budget=output_budget,
    )
