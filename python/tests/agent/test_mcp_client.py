from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

from rag_agentic.application.agent_collaboration import DelegatedMCPCallGuard
from rag_agentic.application.mcp_runtime import create_mcp_runtime_tools
from rag_agentic.agent.mcp_catalog import (
    MCPCallAuthorizationDecision,
    MCPRequestScope,
    MCPCatalog,
    MCPService,
)
from rag_agentic.agent.mcp_client import (
    MCPConnectionConfig,
    SDKMCPDirectoryAdapter,
)
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.security import set_ssrf_whitelist_from_raw


class _ConnectionProvider:
    def __init__(self, config):
        self.config = config
        self.scopes = []

    def get_connection(self, scope, service_id):
        self.scopes.append((scope, service_id))
        return self.config if service_id == self.config.service_id else None


def test_mcp_runtime_composes_delegated_guard_from_collaboration_dependencies():
    scope = MCPRequestScope(tenant_id=17, principal="user-3")
    runtime, prompts = object(), object()
    catalog = create_mcp_runtime_tools(
        scope,
        [],
        _ConnectionProvider(None),
        collaboration_runtime=runtime,
        prompt_store=prompts,
    )
    assert isinstance(catalog._call_guard, DelegatedMCPCallGuard)
    assert catalog._call_guard.runtime is runtime
    assert catalog._call_guard.prompts is prompts

    custom = object()
    overridden = create_mcp_runtime_tools(
        scope,
        [],
        _ConnectionProvider(None),
        call_guard=custom,
        collaboration_runtime=runtime,
        prompt_store=prompts,
    )
    assert overridden._call_guard is custom

    with pytest.raises(ValueError, match="must be supplied together"):
        create_mcp_runtime_tools(
            scope,
            [],
            _ConnectionProvider(None),
            collaboration_runtime=runtime,
        )


class _MCPHandler(BaseHTTPRequestHandler):
    requests = []
    call_arguments = []
    valid_auth_headers = True
    paginate_tools = False
    read_only = True

    def do_GET(self):
        self.send_response(405)
        self.end_headers()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        request = json.loads(body, parse_float=Decimal, parse_int=int)
        self.__class__.requests.append(request)
        self.__class__.valid_auth_headers &= self.headers.get("X-Base") == "custom" and self.headers.get("X-API-Key") == "secret-key"
        method = request.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": "2025-06-18",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "Orders", "version": "1"},
            }
            self._send_json({"jsonrpc": "2.0", "id": request["id"], "result": result})
        elif method == "notifications/initialized":
            self.send_response(202)
            self.end_headers()
        elif method == "tools/list":
            if self.__class__.paginate_tools:
                cursor = request.get("params", {}).get("cursor")
                name = "get_order_page_2" if cursor == "page-2" else "get_order"
                result = {"tools": [{"name": name, "inputSchema": {"type": "object"}}]}
                if cursor is None:
                    result["nextCursor"] = "page-2"
                self._send_json({"jsonrpc": "2.0", "id": request["id"], "result": result})
                return
            self._send_json({
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {"tools": [{
                    "name": "get_order",
                    "description": "Return order information",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"ratio": {"type": "number"}},
                        "required": ["ratio"],
                    },
                    "annotations": {"readOnlyHint": self.__class__.read_only},
                }]},
            })
        elif method == "tools/call":
            self.__class__.call_arguments.append(request["params"]["arguments"])
            self._send_json_raw(
                '{"jsonrpc":"2.0","id":' + json.dumps(request["id"]) +
                ',"result":{"content":[{"type":"text","text":"order found"}],'
                '"structuredContent":{"id":9007199254740993,"ratio":0.1234567890123456789}}}'
            )
        else:
            self.send_error(404, "unknown MCP method")

    def _send_json(self, value):
        self._send_json_raw(json.dumps(value, separators=(",", ":")))

    def _send_json_raw(self, value):
        body = value.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Mcp-Protocol-Version", "2025-06-18")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format, *_args):
        return


def test_sdk_adapter_runs_mcp_over_ssrf_transport_and_preserves_json_numbers():
    _MCPHandler.requests = []
    _MCPHandler.call_arguments = []
    _MCPHandler.valid_auth_headers = True
    set_ssrf_whitelist_from_raw("127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        scope = MCPRequestScope(tenant_id=17, principal="user-3")
        config = MCPConnectionConfig(
            service_id="orders",
            name="Orders",
            url=f"http://127.0.0.1:{server.server_port}/mcp",
            headers={"X-Base": "service"},
            custom_headers={"X-Base": "custom"},
            auth_type="api_key",
            api_key="secret-key",
        )
        provider = _ConnectionProvider(config)
        service = MCPService(id="orders", name="Orders")
        context = ToolCallContext(tool_call_id="call-1", iteration=0)
        catalog = create_mcp_runtime_tools(
            scope,
            [service],
            provider,
            scope_provider=lambda _context: scope,
        )

        current = SDKMCPDirectoryAdapter(provider).lookup_service(scope, "orders")
        assert current is not None
        assert not hasattr(current, "api_key")

        listing = catalog.discover(
            {"mode": "list_tools", "server_id": "orders"}, context,
        )
        listed_tool = json.loads(listing.output)["tools"][0]
        assert listed_tool["name"] == "get_order"
        described = catalog.discover(
            {"mode": "describe", "server_id": "orders", "tool_name": "get_order"},
            context,
        )
        assert json.loads(described.output)["input_schema"]["properties"]["ratio"]["type"] == "number"
        result = catalog.call(
            {
                "tool_ref": json.loads(described.output)["tool_ref"],
                "arguments": {"ratio": Decimal("0.1234567890123456789")},
            },
            context,
        )

        assert result.success
        assert "order found" in result.output
        assert result.output.endswith(
            'Structured content:\n{"id":9007199254740993,"ratio":0.1234567890123456789}'
        )
        assert _MCPHandler.call_arguments == [{"ratio": Decimal("0.1234567890123456789")}]
        assert _MCPHandler.valid_auth_headers
        assert provider.scopes and all(item == (scope, "orders") for item in provider.scopes)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        set_ssrf_whitelist_from_raw("")


class _Authorizer:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []
        self.executed = []

    def authorize(self, scope, target, arguments, context):
        self.calls.append((scope, target.definition.name, dict(arguments), context.tool_call_id))
        return self.decision

    def mark_executed(self, pending_id):
        self.executed.append(pending_id)


def _write_tool_catalog(server, authorizer=None):
    scope = MCPRequestScope(tenant_id=17, principal="user-3")
    config = MCPConnectionConfig(
        service_id="orders", name="Orders",
        url=f"http://127.0.0.1:{server.server_port}/mcp",
    )
    catalog = MCPCatalog(
        scope, [MCPService(id="orders", name="Orders")],
        SDKMCPDirectoryAdapter(_ConnectionProvider(config)),
        scope_provider=lambda _context: scope,
        call_authorizer=authorizer,
    )
    context = ToolCallContext(tool_call_id="write-call", iteration=0)
    description = catalog.discover(
        {"mode": "describe", "server_id": "orders", "tool_name": "get_order"},
        context,
    )
    return catalog, context, json.loads(description.output)["tool_ref"]


def test_write_tool_without_authorizer_fails_before_upstream_call():
    _MCPHandler.requests = []
    _MCPHandler.call_arguments = []
    _MCPHandler.read_only = False
    set_ssrf_whitelist_from_raw("127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        catalog, context, ref = _write_tool_catalog(server)
        result = catalog.call({"tool_ref": ref, "arguments": {"ratio": 1}}, context)
        assert not result.success
        assert "approval is unavailable" in result.error
        assert _MCPHandler.call_arguments == []
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        _MCPHandler.read_only = True
        set_ssrf_whitelist_from_raw("")


def test_approved_write_uses_schema_validated_replacement_arguments():
    _MCPHandler.requests = []
    _MCPHandler.call_arguments = []
    _MCPHandler.read_only = False
    set_ssrf_whitelist_from_raw("127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    authorizer = _Authorizer(MCPCallAuthorizationDecision(
        approved=True, arguments={"ratio": Decimal("2.5")}, pending_id="pending-1",
    ))
    try:
        catalog, context, ref = _write_tool_catalog(server, authorizer)
        result = catalog.call({"tool_ref": ref, "arguments": {"ratio": 1}}, context)
        assert result.success
        assert len(authorizer.calls) == 1
        assert authorizer.calls[0][1:] == ("get_order", {"ratio": 1}, "write-call")
        assert _MCPHandler.call_arguments == [{"ratio": Decimal("2.5")}]
        assert authorizer.executed == ["pending-1"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        _MCPHandler.read_only = True
        set_ssrf_whitelist_from_raw("")


def test_invalid_approved_arguments_are_rejected_before_upstream_call():
    _MCPHandler.requests = []
    _MCPHandler.call_arguments = []
    _MCPHandler.read_only = False
    set_ssrf_whitelist_from_raw("127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    authorizer = _Authorizer(MCPCallAuthorizationDecision(
        approved=True, arguments={"unexpected": "value"}, pending_id="pending-2",
    ))
    try:
        catalog, context, ref = _write_tool_catalog(server, authorizer)
        result = catalog.call({"tool_ref": ref, "arguments": {"ratio": 1}}, context)
        assert not result.success
        assert "Approved MCP arguments are invalid" in result.error
        assert _MCPHandler.call_arguments == []
        assert authorizer.executed == []
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        _MCPHandler.read_only = True
        set_ssrf_whitelist_from_raw("")


def test_oauth_connection_fails_closed_until_python_token_lifecycle_is_wired():
    config = MCPConnectionConfig(
        service_id="private",
        name="Private",
        url="https://mcp.example.test",
        auth_type="oauth",
    )

    try:
        config.request_headers()
    except RuntimeError as exc:
        assert "OAuth MCP transport is not configured" in str(exc)
    else:
        raise AssertionError("OAuth must not silently connect without per-user tokens")


def test_sdk_adapter_collects_all_bounded_tool_list_pages():
    _MCPHandler.paginate_tools = True
    set_ssrf_whitelist_from_raw("127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MCPHandler)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        scope = MCPRequestScope(tenant_id=17, principal="user-3")
        config = MCPConnectionConfig(
            service_id="orders", name="Orders",
            url=f"http://127.0.0.1:{server.server_port}/mcp",
        )
        adapter = SDKMCPDirectoryAdapter(_ConnectionProvider(config))
        service = MCPService(id="orders", name="Orders")

        tools = adapter.list_tools(scope, service, live=False)

        assert [tool.name for tool in tools] == ["get_order", "get_order_page_2"]
    finally:
        _MCPHandler.paginate_tools = False
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
        set_ssrf_whitelist_from_raw("")
