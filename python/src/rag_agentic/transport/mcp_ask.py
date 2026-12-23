"""MCP SDK adapter for the endpoint-scoped ask application service."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import inspect
from typing import Any

from mcp.server import Server
from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

from rag_agentic.application.mcp_ask import AskEndpoint, MCPAskService

ASK_TOOL_NAME = "ask"


EndpointResolver = Callable[[], AskEndpoint | Awaitable[AskEndpoint]]


def ask_tool_definition() -> Tool:
    """Describe ask's public MCP input contract."""
    return Tool(
        name=ASK_TOOL_NAME,
        description=(
            "Ask the workspace a question and get a synthesized answer with citations. "
            "The endpoint's configured agent and knowledge scope are used. Pass the returned "
            "session_id on follow-up questions to continue that conversation."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question to answer"},
                "session_id": {
                    "type": "string",
                    "description": "Session id returned by a previous ask call",
                },
                "knowledge_base_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional knowledge base ids or names to retrieve from",
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
        annotations=ToolAnnotations(readOnlyHint=False),
    )


def register_mcp_ask_tool(
    server: Server[Any, Any],
    service: MCPAskService,
    endpoint_resolver: EndpointResolver,
) -> None:
    """Register `ask`; the host resolver must return the authenticated endpoint.

    The resolver is evaluated in the MCP call's async context so hosts can bind
    it to their request-local authentication context. Synchronous QA execution
    runs in a worker thread and does not block unrelated MCP requests.
    """

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [ask_tool_definition()]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any]) -> CallToolResult:
        if name != ASK_TOOL_NAME:
            return _error(f"unknown tool: {name}")
        try:
            endpoint = endpoint_resolver()
            if inspect.isawaitable(endpoint):
                endpoint = await endpoint
            question = arguments.get("question")
            if not isinstance(question, str):
                return _error("question is required")
            raw_selectors = arguments.get("knowledge_base_ids", ())
            if not isinstance(raw_selectors, list) or any(not isinstance(item, str) for item in raw_selectors):
                return _error("knowledge_base_ids must be an array of strings")
            session_id = arguments.get("session_id", "")
            if not isinstance(session_id, str):
                return _error("session_id must be a string")
            response = await asyncio.to_thread(
                service.ask,
                endpoint,
                question,
                session_id=session_id,
                knowledge_base_ids=raw_selectors,
            )
            return CallToolResult(
                content=[TextContent(type="text", text=response.text_content())],
                structuredContent=response.structured_content(),
            )
        except Exception as exc:
            return _error(str(exc))


def _error(message: str) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text=message)], isError=True)


__all__ = ["ASK_TOOL_NAME", "ask_tool_definition", "register_mcp_ask_tool"]
