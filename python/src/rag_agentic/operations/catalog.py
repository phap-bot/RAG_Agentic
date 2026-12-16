"""Validated, access-filtered operation catalog for agent tool discovery.

This ports the safety boundary from Tencent/WeKnora's
``internal/agent/operations/catalog.go``; see the repository LICENSE. The
catalog is intentionally opt-in by route area, risk, and declared parameters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from rag_agentic.agent import policy
from rag_agentic.operations.contracts import (
    Operation,
    RISK_DESTRUCTIVE,
    RISK_PROBE,
    RISK_READ,
    RISK_WRITE,
)


MAX_APPROVAL_ITEMS = 20
MAX_DECLARED_RESULT_ITEMS = 500
_ID = re.compile(r"^[a-z][a-z_]*\.[a-z][a-z_]*$")
_PARAM = re.compile(r"^[a-z][a-z0-9_]*$")
_ROUTE_PARAM = re.compile(r"^[:*][A-Za-z_][A-Za-z0-9_]*$")
_RISKS = {RISK_READ, RISK_PROBE, RISK_WRITE, RISK_DESTRUCTIVE}
_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE"}
_ROLES = {"viewer": 10, "contributor": 20, "admin": 30, "owner": 40}
_ALLOWED_AREAS = {
    "knowledge-bases", "shared-knowledge-bases", "knowledge", "knowledgebase", "chunks", "faq",
    "agents", "skills", "automations", "models", "mcp-services", "web-search-providers", "datasource",
    "sandbox-configs", "sessions", "messages", "artifacts",
}
_READ_ONLY_AREAS = {"sessions", "messages", "artifacts", "system"}
_FORBIDDEN_SEGMENTS = {
    "shares", "embed-channels", "im-channels", "credentials", "validate-credentials", "oauth",
    "guidance", "transcript", "install-events",
}
_SYSTEM_ADMIN_ROUTES = {
    "system/admin/list", "system/admin/users", "system/admin/settings-summary",
    "system/admin/runtime/queues", "system/admin/runtime/queues/:queue/tasks",
}


class CatalogError(ValueError):
    """An operation declaration violates the catalog's safety contract."""


@dataclass(frozen=True)
class Access:
    """Caller permissions used to filter the operations offered to a run."""

    level: str
    role: str = "viewer"
    enforce_role: bool = False
    system_admin: bool = False

    def needs_approval(self, operation: Operation) -> bool:
        return policy.decide(
            policy.Action(operation.risk, operation.always_confirm), policy.Rules(self.level)
        ) is not policy.Verdict.ALLOW


@dataclass(frozen=True)
class Withholding:
    read_only: bool = False
    system_admin: bool = False
    role: str = ""


class Catalog:
    """Immutable, validated operation definitions sorted by stable ID."""

    def __init__(self, operations: Iterable[Operation]) -> None:
        ordered = sorted(operations, key=lambda item: item.id)
        self._by_id: dict[str, Operation] = {}
        for operation in ordered:
            if operation.id in self._by_id:
                raise CatalogError(f'operation "{operation.id}" declared twice')
            if not operation.role:
                operation.role = _default_role(operation.risk)
            self._validate_operation(operation)
            self._by_id[operation.id] = operation
        for operation in ordered:
            self._validate_target(operation)

    def get(self, operation_id: str) -> Operation | None:
        return self._by_id.get(operation_id)

    def all(self) -> list[Operation]:
        return list(self._by_id.values())

    def find(self, query: str = "", domain: str = "") -> list[Operation]:
        terms = query.lower().split()
        domain = domain.strip().lower()
        output = []
        for operation in self._by_id.values():
            if domain and operation.domain != domain:
                continue
            haystack = f"{operation.id} {operation.summary} {operation.description}".lower()
            if all(term in haystack for term in terms):
                output.append(operation)
        return output

    def domains(self) -> list[str]:
        return list(dict.fromkeys(operation.domain for operation in self._by_id.values()))

    def withheld(self, access: Access, operation: Operation) -> Withholding | None:
        if not policy.offered(access.level, operation.risk):
            return Withholding(read_only=True)
        if operation.system_admin and not access.system_admin:
            return Withholding(system_admin=True)
        if not operation.system_admin and access.enforce_role and _ROLES.get(access.role, 0) < _ROLES[operation.role]:
            return Withholding(role=operation.role)
        if operation.target:
            target_ids = [operation.target.operation]
            if operation.target.items:
                target_ids.append(operation.target.items.operation)
            for target_id in target_ids:
                target = self.get(target_id)
                if target is None:
                    return Withholding()
                reason = self.withheld(access, target)
                if reason:
                    return reason
        return None

    def for_access(self, access: Access) -> Catalog:
        return Catalog(operation for operation in self.all() if self.withheld(access, operation) is None)

    def _validate_operation(self, op: Operation) -> None:
        def fail(message: str) -> None:
            raise CatalogError(f'operation "{op.id}": {message}')

        if not _ID.fullmatch(op.id):
            fail("id must look like domain.verb")
        if not op.summary.strip():
            fail("summary is required")
        if op.risk not in _RISKS:
            fail(f"invalid risk {op.risk!r}")
        if op.method not in _METHODS:
            fail(f"unsupported method {op.method!r}")
        if op.risk == RISK_READ and op.method != "GET":
            fail("read operations must use GET")
        if op.risk == RISK_PROBE and op.method != "POST":
            fail("probe operations must use POST")
        if op.risk == RISK_PROBE and (op.target or op.label_param):
            fail("probe operations change nothing, so they take no approval target")
        if op.risk != RISK_READ and op.method == "GET":
            fail("GET operations must be read-only")
        if op.method == "DELETE" and op.risk != RISK_DESTRUCTIVE:
            fail("DELETE operations must be destructive")
        if op.risk in {RISK_WRITE, RISK_DESTRUCTIVE} and op.target is None and not op.label_param:
            fail("mutating operations must declare a target")
        if op.label_param:
            param = op.param(op.label_param)
            if op.target or op.risk != RISK_WRITE or op.method != "POST":
                fail("label_param is for a POST write without a target")
            if param is None or param.type != "string" or not param.required:
                fail(f'label_param "{op.label_param}" must be a required string param')
        if op.always_confirm and op.risk != RISK_WRITE:
            fail("always_confirm is for writes; destructive operations always ask")
        if op.role not in _ROLES:
            fail(f"invalid role {op.role!r}")

        route_params, area = _parse_route(op.route)
        rest = op.route.removeprefix("/api/v1/")
        if (rest in _SYSTEM_ADMIN_ROUTES) != op.system_admin:
            fail(f"route {op.route!r} requires matching system_admin declaration")
        if op.system_admin and (op.risk != RISK_READ or op.method != "GET"):
            fail("system administrator operations must be read-only GET requests")
        if area in _READ_ONLY_AREAS and op.risk in {RISK_WRITE, RISK_DESTRUCTIVE}:
            fail(f"route {op.route!r} is in an area an agent may only read")
        if area == "tenants" and op.method != "GET" and not (
            op.route == "/api/v1/tenants/current" and op.method == "PATCH" and op.risk == RISK_WRITE
        ):
            fail(f"route {op.route!r} only permits current workspace reads and profile patches")

        names: set[str] = set()
        wire: set[tuple[str, str]] = set()
        path_params: set[str] = set()
        for param in op.params:
            if not _PARAM.fullmatch(param.name):
                fail(f'param "{param.name}": invalid name')
            if param.name in names:
                fail(f'param "{param.name}" declared twice')
            names.add(param.name)
            if not param.description.strip():
                fail(f'param "{param.name}": description is required')
            if param.type not in {"string", "integer", "number", "boolean", "string_list", "integer_list"}:
                fail(f'param "{param.name}": invalid type {param.type!r}')
            if param.enum and param.type not in {"string", "string_list"}:
                fail(f'param "{param.name}": enum requires a string type')
            if param.maximum > 0 and (param.type != "integer" or param.minimum > param.maximum):
                fail(f'param "{param.name}": invalid integer bounds')
            if param.max_bytes and (param.type not in {"string", "string_list"} or not 1 <= param.max_bytes <= 800_000):
                fail(f'param "{param.name}": invalid string length')
            if param.location == "path":
                if param.type not in {"string", "integer"} or not param.required:
                    fail(f'path param "{param.name}" must be a required string or integer')
                if param.type == "integer" and op.route.endswith("/*" + param.wire_key):
                    fail(f'path param "{param.name}": a catch-all must be a string')
                if param.wire_key not in route_params:
                    fail(f'path param "{param.name}" has no route segment {param.wire_key!r}')
                path_params.add(param.wire_key)
            elif param.location == "body":
                if op.method == "GET":
                    fail(f'param "{param.name}": {op.method} requests carry no body')
            elif param.location != "query":
                fail(f'param "{param.name}": invalid location {param.location!r}')
            pair = (param.location, param.wire_key)
            if pair in wire:
                fail(f'param "{param.name}": {param.location} key {param.wire_key!r} declared twice')
            wire.add(pair)
        for name in route_params - path_params:
            fail(f'route segment {name!r} has no param')

        result = op.result or _empty_result()
        if result.max_items < 0 or result.max_items > MAX_DECLARED_RESULT_ITEMS:
            fail(f"max_items must be between 0 and {MAX_DECLARED_RESULT_ITEMS}")
        if result.list_result and not result.root and result.meta:
            fail("a list result at the body root cannot have meta fields")
        outputs: set[str] = set()
        for field in [*result.fields, *result.meta]:
            if not field.source:
                fail("result field with empty path")
            key = field.output_key
            if key in outputs:
                fail(f"result key {key!r} declared twice")
            outputs.add(key)
            self._validate_item_fields(op, key, field.items)

    def _validate_item_fields(self, op: Operation, parent: str, fields: list) -> None:
        seen: set[str] = set()
        for field in fields:
            if not field.source:
                raise CatalogError(f'operation "{op.id}": result field {parent!r} has an item with empty path')
            if field.items:
                raise CatalogError(f'operation "{op.id}": result field {parent!r}: items cannot hold lists of objects')
            if field.output_key in seen:
                raise CatalogError(f'operation "{op.id}": result field {parent!r}: item key {field.output_key!r} declared twice')
            seen.add(field.output_key)

    def _validate_target(self, op: Operation) -> None:
        target = op.target
        if target is None:
            return
        self._validate_read(op, target.operation, target.label, "", "")
        if target.items is None:
            return
        listing = op.param(target.items.param)
        if listing is None or not listing.required or listing.type not in {"string_list", "integer_list"}:
            raise CatalogError(f'operation "{op.id}": target items {target.items.param!r} must be a required list')
        if not 1 <= listing.max_items <= MAX_APPROVAL_ITEMS:
            raise CatalogError(f'operation "{op.id}": target items {target.items.param!r} must be capped at {MAX_APPROVAL_ITEMS} or fewer')
        item_type = "integer" if listing.type == "integer_list" else "string"
        self._validate_read(op, target.items.operation, target.items.label, target.items.as_name, item_type)

    def _validate_read(self, op: Operation, target_id: str, label: str, item: str, item_type: str) -> None:
        target = self.get(target_id)
        if target is None:
            raise CatalogError(f'operation "{op.id}": target {target_id!r} is not in the catalog')
        if target.risk != RISK_READ:
            raise CatalogError(f'operation "{op.id}": target {target.id!r} must be a read operation')
        if target.result and target.result.list_result:
            raise CatalogError(f'operation "{op.id}": target {target.id!r} must return a single object')
        if item:
            param = target.param(item)
            if param is None or param.type != item_type or not param.required:
                raise CatalogError(f'operation "{op.id}": target {target.id!r} has no required {item_type} param {item!r} for each item')
            if op.param(item):
                raise CatalogError(f'operation "{op.id}": target item param {item!r} is also a param of {op.id!r}')
        for param in target.params:
            if param.name == item:
                continue
            own = op.param(param.name)
            if own is None or own.type != param.type:
                raise CatalogError(f'operation "{op.id}": target param {param.name!r} is not declared with the same type')
            if param.required and not own.required:
                raise CatalogError(f'operation "{op.id}": target param {param.name!r} is required by the target')
        result = target.result
        if result and any(field.output_key == label for field in result.fields):
            return
        raise CatalogError(f'operation "{op.id}": target label {label!r} is not a result field of {target.id!r}')


def _empty_result():
    from rag_agentic.operations.contracts import Result

    return Result()


def _default_role(risk: str) -> str:
    return "contributor" if risk in {RISK_WRITE, RISK_DESTRUCTIVE} else "viewer"


def _parse_route(route: str) -> tuple[set[str], str]:
    prefix = "/api/v1/"
    if not route.startswith(prefix):
        raise CatalogError(f"route {route!r} must be under /api/v1")
    rest = route[len(prefix):]
    area = rest.partition("/")[0]
    current_workspace = rest in {"tenants/current", "tenants/current/members"}
    allowed = (
        area in _ALLOWED_AREAS or rest in {"system/parser-engines", "system/info"}
        or current_workspace or rest in _SYSTEM_ADMIN_ROUTES
    )
    if not allowed or (area == "sandbox-configs" and not _sandbox_skills_route(rest)):
        raise CatalogError(f"route {route!r} is outside the areas an agent may reach")
    params: set[str] = set()
    segments = route.removeprefix("/").split("/")
    for index, segment in enumerate(segments):
        if not segment:
            raise CatalogError(f"route {route!r} has an empty segment")
        if segment in _FORBIDDEN_SEGMENTS:
            raise CatalogError(f"route {route!r} reaches {segment!r}, which an agent may not")
        if segment[0] in ":*":
            if not _ROUTE_PARAM.fullmatch(segment):
                raise CatalogError(f"route {route!r} has an invalid parameter {segment!r}")
            if segment[0] == "*" and index != len(segments) - 1:
                raise CatalogError(f"route {route!r}: catch-all must be last")
            params.add(segment[1:])
            continue
        if any(not (char.islower() or char.isdigit() or char in "-_") for char in segment):
            raise CatalogError(f"route {route!r} has an invalid segment {segment!r}")
    return params, area


def _sandbox_skills_route(rest: str) -> bool:
    segments = rest.split("/")
    return len(segments) >= 3 and segments[0] == "sandbox-configs" and segments[1].startswith(":") and segments[2] == "skills"
