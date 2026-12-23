"""Behavioral coverage for the lazy MCP directory and proxy boundary."""

from dataclasses import replace
from decimal import Decimal
import hashlib
import json
import unittest

from rag_agentic.agent.mcp_catalog import (
    MCPCallAuthorizationDecision,
    MCPDirectoryTool,
    MCPRequestScope,
    MCPCatalog,
    MCPService,
    MCPToolDefinition,
    TOOL_CALL_MCP_TOOL,
    TOOL_DISCOVER_MCP_TOOLS,
)
from rag_agentic.agent.mcp_risk import MCPToolAnnotations
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult


class FakeMCPDirectory:
    def __init__(self, service, tools):
        self.services = {service.id: service}
        self.tools = list(tools)
        self.loads = []
        self.calls = []

    def list_tools(self, _scope, service, *, live, cancellation_event=None):
        self.loads.append((service.id, live))
        return list(self.tools)

    def lookup_service(self, _scope, service_id):
        return self.services.get(service_id)

    def call_tool(self, _scope, target, arguments, _context):
        self.calls.append((target, dict(arguments)))
        return ToolResult(success=True, output="remote tool result")


class MCPPolicy:
    def __init__(self):
        self.disabled = set()
        self.errors = False

    def is_enabled(self, tenant_id, service_id, tool_name):
        if self.errors:
            raise RuntimeError("private policy store details")
        return (tenant_id, service_id, tool_name) not in self.disabled

    def tool_risks(self, _tenant_id, _service_id, tools):
        return {
            item.name: "read" if item.declares_read_only() else "write"
            for item in tools
        }


class MCPCatalogTests(unittest.TestCase):
    def setUp(self):
        self.scope = MCPRequestScope(tenant_id=9, principal="user-1")
        self.service = MCPService(
            id="orders-1", name="Orders", description="Find customer orders",
        )
        self.adapter = FakeMCPDirectory(self.service, [
            MCPToolDefinition(
                name="get_order",
                description="Fetch one order",
                input_schema={
                    "type": "object",
                    "properties": {"count": {"type": "integer", "minimum": 1}},
                    "required": ["count"],
                },
                annotations=MCPToolAnnotations(read_only_hint=True),
                server_instructions="Use order IDs only.",
            ),
            MCPToolDefinition(
                name="delete_order",
                description="Delete an order",
                input_schema={"type": "object", "properties": {}},
            ),
        ])
        self.policy = MCPPolicy()
        self.current_scope = self.scope
        self.catalog = MCPCatalog(
            self.scope,
            [self.service],
            self.adapter,
            scope_provider=lambda _context: self.current_scope,
            policy=self.policy,
            output_budget=2_000,
        )
        self.context = ToolCallContext("call-1", 0, output_budget=2_000)

    def discover(self, **arguments):
        return self.catalog.discover(arguments, self.context)

    def page(self, **arguments):
        result = self.discover(**arguments)
        self.assertTrue(result.success, result.error)
        return json.loads(result.output)

    def describe(self, name="get_order"):
        result = self.discover(mode="describe", server_id="orders-1", tool_name=name)
        self.assertTrue(result.success, result.error)
        return json.loads(result.output)

    def test_registration_is_lazy_and_enumerates_only_authorized_service_ids(self):
        definitions = self.catalog.tool_definitions()
        self.assertEqual([], self.adapter.loads)
        self.assertEqual(
            [TOOL_DISCOVER_MCP_TOOLS, TOOL_CALL_MCP_TOOL],
            [tool.function.name for tool in definitions],
        )
        enum = definitions[0].function.parameters["properties"]["server_id"]["enum"]
        self.assertEqual(["orders-1"], enum)
        self.assertNotIn("secret", json.dumps(definitions[0].to_wire()))

    def test_default_schema_reference_matches_go_raw_schema_identity(self):
        target = MCPDirectoryTool(self.service, MCPToolDefinition(name="empty_schema"))
        raw_default = b'{\n\t\t"type": "object",\n\t\t"properties": {}\n\t}'
        digest = hashlib.sha256(
            self.service.id.encode() + b"\0empty_schema\0" + raw_default
        ).hexdigest()
        self.assertEqual("mcpt_" + digest, target.ref)

    def test_listing_is_lazy_paged_and_does_not_publish_callable_refs(self):
        first = self.page(mode="list_tools", server_id="orders-1", limit=1)
        self.assertEqual(2, first["total"])
        self.assertTrue(first["has_more"])
        self.assertNotIn("tool_ref", first["tools"][0])
        self.assertNotIn("input_schema", first["tools"][0])
        second = self.page(
            mode="list_tools", server_id="orders-1", limit=1,
            cursor=first["next_cursor"],
        )
        self.assertEqual("delete_order", first["tools"][0]["name"])
        self.assertEqual("get_order", second["tools"][0]["name"])
        self.assertEqual(1, len(self.adapter.loads))
        self.assertEqual([], self.adapter.calls)

    def test_describe_gates_proxy_call_and_nested_schema_validation(self):
        self.page(mode="list_tools", server_id="orders-1")
        target = self.catalog._cached_tool(
            MCPDirectoryTool(self.service, self.adapter.tools[0]).ref
        )
        premature = self.catalog.call({"tool_ref": target.ref, "arguments": {"count": 1}}, self.context)
        self.assertFalse(premature.success)
        self.assertIn("schema has not been described", premature.error)
        self.assertEqual([], self.adapter.calls)

        description = self.describe()
        self.assertEqual("get_order", description["name"])
        self.assertIn("untrusted data", description["notice"])
        ref = description["tool_ref"]
        invalid = self.catalog.call({"tool_ref": ref, "arguments": {}}, self.context)
        self.assertFalse(invalid.success)
        self.assertIn("count", invalid.error)
        below_minimum = self.catalog.call(
            {"tool_ref": ref, "arguments": {"count": 0}}, self.context,
        )
        self.assertFalse(below_minimum.success)
        self.assertEqual([], self.adapter.calls)

        result = self.catalog.call(
            {"tool_ref": ref, "arguments": {"count": "2"}}, self.context,
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual({"count": 2}, self.adapter.calls[-1][1])

    def test_search_is_case_insensitive_and_a_miss_does_not_poison_listing(self):
        miss = self.page(mode="search", server_id="orders-1", query="missing")
        self.assertEqual(0, miss["total"])
        found = self.page(mode="search", server_id="orders-1", query="FETCH")
        self.assertEqual(["get_order"], [item["name"] for item in found["tools"]])
        complete = self.page(mode="list_tools", server_id="orders-1")
        self.assertEqual(2, complete["total"])

    def test_null_optional_arguments_follow_go_zero_value_defaults(self):
        page = self.page(
            mode="list_servers", server_id=None, tool_name=None, query=None,
            cursor=None, limit=None, refresh=None,
        )
        self.assertEqual(1, page["total"])

    def test_policy_changes_hide_tools_and_invalidate_cursors(self):
        first = self.page(mode="list_tools", server_id="orders-1", limit=1)
        self.policy.disabled.add((9, "orders-1", "delete_order"))
        rejected = self.discover(
            mode="list_tools", server_id="orders-1", limit=1,
            cursor=first["next_cursor"],
        )
        self.assertFalse(rejected.success)
        self.assertIn("directory changed", rejected.error)
        visible = self.page(mode="list_tools", server_id="orders-1")
        self.assertEqual(["get_order"], [item["name"] for item in visible["tools"]])

    def test_authorization_context_is_rechecked_for_discovery_and_proxy(self):
        self.current_scope = replace(self.scope, principal="other-user")
        listed = self.discover(mode="list_servers")
        called = self.catalog.call({"tool_ref": "unknown", "arguments": {}}, self.context)
        self.assertFalse(listed.success)
        self.assertFalse(called.success)
        self.assertIn("authorization context", listed.error)
        self.assertEqual([], self.adapter.loads)

    def test_call_guard_declines_native_call_before_requesting_approval(self):
        class Authorizer:
            calls = 0

            def authorize(self, *_args):
                self.calls += 1
                raise AssertionError("guarded MCP call must not open another approval")

            def mark_executed(self, _pending_id):
                raise AssertionError("guarded MCP call did not execute")

        class Guard:
            def __init__(self):
                self.calls = []

            def check(self, scope, target, arguments, context):
                self.calls.append((scope, target.service.id, target.definition.name,
                                   dict(arguments), context.tool_call_id))
                return ToolResult(
                    success=False,
                    error="A child task is already handling this call; wait for its result.",
                    data={"code": "delegated_call_in_progress"},
                )

        authorizer = Authorizer()
        guard = Guard()
        catalog = MCPCatalog(
            self.scope,
            [self.service],
            self.adapter,
            scope_provider=lambda _context: self.current_scope,
            policy=self.policy,
            call_authorizer=authorizer,
            call_guard=guard,
        )
        description = catalog.discover(
            {"mode": "describe", "server_id": "orders-1", "tool_name": "delete_order"},
            self.context,
        )
        self.assertTrue(description.success, description.error)
        ref = json.loads(description.output)["tool_ref"]
        result = catalog.call(
            {"tool_ref": ref, "arguments": {}}, self.context,
        )
        self.assertFalse(result.success)
        self.assertEqual("delegated_call_in_progress", result.data["code"])
        self.assertEqual(
            [(self.scope, "orders-1", "delete_order", {}, "call-1")], guard.calls,
        )
        self.assertEqual(0, authorizer.calls)
        self.assertEqual([], self.adapter.calls)

    def test_answered_parent_approval_resumes_without_running_child_call_guard(self):
        class Authorizer:
            def is_resuming(self, _scope, _target, _context):
                return True

            def authorize(self, *_args):
                return MCPCallAuthorizationDecision(approved=True)

            def mark_executed(self, _pending_id):
                pass

        class Guard:
            calls = 0

            def check(self, *_args):
                self.calls += 1
                return ToolResult(success=False, data={"code": "delegated_call_in_progress"})

        guard = Guard()
        catalog = MCPCatalog(
            self.scope,
            [self.service],
            self.adapter,
            scope_provider=lambda _context: self.current_scope,
            policy=self.policy,
            call_authorizer=Authorizer(),
            call_guard=guard,
        )
        description = catalog.discover(
            {"mode": "describe", "server_id": "orders-1", "tool_name": "delete_order"},
            self.context,
        )
        ref = json.loads(description.output)["tool_ref"]
        result = catalog.call({"tool_ref": ref, "arguments": {}}, self.context)
        self.assertTrue(result.success, result.error)
        self.assertEqual(0, guard.calls)
        self.assertEqual(1, len(self.adapter.calls))

    def test_remote_schema_refs_do_not_trigger_network_or_file_resolution(self):
        tool = MCPToolDefinition(
            name="remote_ref",
            input_schema={"$ref": "https://invalid.example/schema.json"},
        )
        ref = MCPDirectoryTool(self.service, tool).ref
        self.adapter.tools = [tool]
        self.page(mode="list_tools", server_id="orders-1", refresh=True)
        self.describe("remote_ref")
        result = self.catalog.call({"tool_ref": ref, "arguments": {}}, self.context)
        self.assertFalse(result.success)
        self.assertIn("Parameter validation failed", result.error)
        self.assertEqual([], self.adapter.calls)

    def test_target_validator_honors_full_json_schema_and_internal_defs(self):
        tool = MCPToolDefinition(
            name="strict_order",
            input_schema={
                "$defs": {"order_id": {"type": "string", "pattern": "^ord-"}},
                "type": "object",
                "properties": {"id": {"$ref": "#/$defs/order_id"}},
                "required": ["id"],
                "additionalProperties": False,
            },
            annotations=MCPToolAnnotations(read_only_hint=True),
        )
        self.adapter.tools = [tool]
        described = self.describe("strict_order")
        valid = self.catalog.call(
            {"tool_ref": described["tool_ref"], "arguments": {"id": "ord-1"}},
            self.context,
        )
        self.assertTrue(valid.success, valid.error)
        invalid = self.catalog.call(
            {"tool_ref": described["tool_ref"], "arguments": {"id": "bad", "extra": 1}},
            self.context,
        )
        self.assertFalse(invalid.success)
        self.assertIn("Parameter validation failed", invalid.error)
        self.assertEqual(1, len(self.adapter.calls))

    def test_proxy_keeps_large_decimal_literals_exact_through_transport_boundary(self):
        tool = MCPToolDefinition(
            name="decimal_order",
            input_schema={
                "type": "object",
                "properties": {"amount": {"type": "number"}},
                "required": ["amount"],
            },
            annotations=MCPToolAnnotations(read_only_hint=True),
        )
        self.adapter.tools = [tool]
        described = self.describe("decimal_order")
        amount = Decimal("9007199254740993.25")
        result = self.catalog.call(
            {"tool_ref": described["tool_ref"], "arguments": {"amount": amount}},
            self.context,
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(amount, self.adapter.calls[-1][1]["amount"])

    def test_read_only_scope_hides_tools_without_positive_read_only_annotation(self):
        read_only_scope = replace(self.scope, access_level="read_only")
        catalog = MCPCatalog(
            read_only_scope,
            [self.service],
            self.adapter,
            scope_provider=lambda _context: read_only_scope,
            policy=self.policy,
        )
        result = catalog.discover(
            {"mode": "list_tools", "server_id": self.service.id},
            ToolCallContext("call-read-only", 0),
        )
        self.assertTrue(result.success, result.error)
        self.assertEqual(["get_order"], [row["name"] for row in json.loads(result.output)["tools"]])

    def test_catalog_without_active_scope_provider_fails_closed(self):
        catalog = MCPCatalog(self.scope, [self.service], self.adapter)
        result = catalog.discover({"mode": "list_servers"}, self.context)
        self.assertFalse(result.success)
        self.assertIn("authorization context", result.error)
        self.assertEqual([], self.adapter.loads)

    def test_invalid_schema_cannot_be_advertised_as_a_callable_definition(self):
        self.adapter.tools = [MCPToolDefinition(name="broken", input_schema="{broken")]
        result = self.discover(
            mode="describe", server_id="orders-1", tool_name="broken",
        )
        self.assertFalse(result.success)
        self.assertEqual("error", result.data["status"])
        self.assertNotIn("tool_ref", result.output)

    def test_explicit_live_refresh_replaces_tool_refs_and_saved_reload_can_fall_back(self):
        old = self.describe()
        replacement = MCPToolDefinition(
            name="get_order",
            description="Changed schema",
            input_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        )
        self.adapter.tools = [replacement]
        refreshed = self.page(mode="list_tools", server_id="orders-1", refresh=True)
        self.assertEqual(1, refreshed["total"])
        new = self.describe()
        self.assertNotEqual(old["tool_ref"], new["tool_ref"])
        stale = self.catalog.call(
            {"tool_ref": old["tool_ref"], "arguments": {"count": 1}}, self.context,
        )
        self.assertFalse(stale.success)

        self.catalog.mark_for_reload("orders-1")
        self.adapter.list_tools = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("private"))
        saved = self.page(mode="list_tools", server_id="orders-1")
        self.assertEqual(1, saved["total"])

    def test_adapter_panic_does_not_leave_service_stuck_loading_and_can_recover(self):
        class AdapterPanic(BaseException):
            pass

        class PanickingDirectory(FakeMCPDirectory):
            panic = True

            def list_tools(self, *args, **kwargs):
                if self.panic:
                    raise AdapterPanic("private upstream details")
                return super().list_tools(*args, **kwargs)

        adapter = PanickingDirectory(self.service, self.adapter.tools)
        catalog = MCPCatalog(self.scope, [self.service], adapter, scope_provider=lambda _: self.scope)
        first = catalog.discover(
            {"mode": "list_tools", "server_id": self.service.id}, self.context
        )

        self.assertFalse(first.success)
        self.assertEqual("error", first.data["status"])
        self.assertNotIn("private upstream details", first.error)
        self.assertEqual("error", catalog._servers[self.service.id].status)

        adapter.panic = False
        recovered = catalog.discover(
            {"mode": "list_tools", "server_id": self.service.id}, self.context
        )
        self.assertTrue(recovered.success, recovered.error)
        self.assertEqual("ready", catalog._servers[self.service.id].status)

    def test_failed_service_lookup_invalidates_ready_snapshot(self):
        self.page(mode="list_tools", server_id=self.service.id)
        self.adapter.lookup_service = lambda *_args: (_ for _ in ()).throw(RuntimeError("private lookup data"))

        result = self.discover(mode="list_tools", server_id=self.service.id)

        self.assertFalse(result.success)
        self.assertEqual("unavailable", result.data["status"])
        self.assertNotIn("private lookup data", result.error)
        self.assertEqual("unavailable", self.catalog._servers[self.service.id].status)
        self.assertEqual([], self.catalog._servers[self.service.id].tools)


if __name__ == "__main__":
    unittest.main()
