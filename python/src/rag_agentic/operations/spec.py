"""Compile Swagger 2.0 ``x-agent`` annotations into safe operation contracts.

Ported from Tencent/WeKnora's ``internal/agent/operations/spec.go``; see the
repository LICENSE. Only explicitly annotated operations, params, and result
fields are exposed to the model.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from rag_agentic.operations.contracts import Field, ItemTarget, Operation, Param, Result, Target


MAX_AGENT_STRING_BYTES = 800_000
MAX_AGENT_FIELD_RUNES = 200_000
MAX_DEFAULT_INTEGER = 2**31 - 1
MAX_SCHEMA_DEPTH = 32
_METHODS = ("get", "post", "put", "patch", "delete")
_SCALARS = {"string", "integer", "number", "boolean"}
_AGENT_META_KEYS = {
    "id", "risk", "target", "label", "require_complete_target", "label_param", "items", "root",
    "max_items", "catch_all", "role", "system_admin", "always_confirm", "method",
}
_ITEM_META_KEYS = {"param", "target", "as", "label"}


class SpecError(ValueError):
    """Malformed or unsafe Swagger operation annotation."""


class _Compiler:
    def __init__(self, document: Mapping[str, Any]) -> None:
        self.base_path = document.get("basePath", "")
        self.paths = document.get("paths") or {}
        self.definitions = document.get("definitions") or {}

    def compile(self) -> list[Operation]:
        operations: list[Operation] = []
        for path in sorted(self.paths):
            path_item = self.paths[path]
            for method in _METHODS:
                raw = path_item.get(method)
                if raw is None:
                    continue
                if not isinstance(raw, Mapping):
                    raise SpecError(f"{method.upper()} {path}: operation must be an object")
                if "x-agent" not in raw:
                    continue
                annotation = raw["x-agent"]
                operation = self._compile_operation(method.upper(), path, raw, annotation)
                if operation is not None:
                    operations.append(operation)
        return operations

    def _compile_operation(
        self, method: str, path: str, source: Mapping[str, Any], annotation: Any
    ) -> Operation | None:
        if not isinstance(annotation, Mapping):
            raise SpecError(f"{method} {path}: x-agent must be an object")
        unknown = set(annotation) - _AGENT_META_KEYS
        if unknown:
            raise SpecError(f"{method} {path}: x-agent has unknown field {sorted(unknown)[0]!r}")
        meta = dict(annotation)
        selected_method = _nullable_string(meta.get("method"), "method")
        if selected_method:
            if not isinstance(selected_method, str) or selected_method.lower() not in _METHODS:
                raise SpecError(f"{method} {path}: x-agent: unknown method {selected_method!r}")
            if selected_method.lower() != method.lower():
                return None

        catch_all = _nullable_string(meta.get("catch_all"), "catch_all")
        route = _gin_route(self.base_path, path, catch_all)
        hint = _nullable_string(source.get("x-agent-hint"), "x-agent-hint")
        system_admin = _bool_value(meta.get("system_admin"), "system_admin")
        always_confirm = _bool_value(meta.get("always_confirm"), "always_confirm")
        op = Operation(
            id=_nullable_string(meta.get("id"), "id"),
            method=method,
            route=route,
            summary=_trim(source.get("summary", "")),
            description=_trim(hint) or _trim(source.get("description", "")),
            risk=_nullable_string(meta.get("risk"), "risk"),
            role=_nullable_string(meta.get("role"), "role"),
            system_admin=system_admin,
            label_param=_nullable_string(meta.get("label_param"), "label_param"),
            always_confirm=always_confirm,
        )
        target_id = _nullable_string(meta.get("target"), "target")
        label = _nullable_string(meta.get("label"), "label")
        require_complete = _bool_value(meta.get("require_complete_target"), "require_complete_target")
        if target_id or label or require_complete:
            if not target_id or not label:
                raise SpecError(f"{method} {path}: x-agent: target and label go together")
            op.target = Target(target_id, label, require_complete=require_complete)
        items = meta.get("items")
        if items is not None:
            if op.target is None:
                raise SpecError(f"{method} {path}: x-agent: items needs a target")
            if not isinstance(items, Mapping) or set(items) - _ITEM_META_KEYS:
                raise SpecError(f"{method} {path}: invalid x-agent items metadata")
            values = [items.get(key, "") for key in ("param", "target", "as", "label")]
            if any(not isinstance(value, str) or not value for value in values):
                raise SpecError(f"{method} {path}: x-agent: items needs param, target, as and label")
            op.target.items = ItemTarget(values[0], values[1], values[2], values[3])

        parameters = source.get("parameters") or []
        if not isinstance(parameters, list):
            raise SpecError(f"{method} {path}: parameters must be an array")
        for parameter in parameters:
            if not isinstance(parameter, Mapping):
                raise SpecError(f"{method} {path}: parameter must be an object")
            try:
                op.params.extend(self._params(parameter))
            except (SpecError, TypeError, ValueError) as exc:
                raise SpecError(f"{method} {path}: param {parameter.get('name', '')!r}: {exc}") from exc
        op.result = self._result(source.get("responses") or {}, meta)
        return op

    def _params(self, source: Mapping[str, Any]) -> list[Param]:
        location = source.get("in", "")
        if location == "body":
            return self._body_params(source)
        name, exposed = _agent_name(source.get("x-agent"), source.get("name", ""))
        required = _bool_value(source.get("required"), "parameter required")
        agent_required = _bool_value(source.get("x-agent-required"), "x-agent-required")
        if not exposed:
            if required:
                raise SpecError("required by the API but not exposed with x-agent")
            return []
        if location not in {"path", "query"}:
            raise SpecError(f"{location} parameters are not supported")
        param = Param(
            name=name,
            location=location,
            type="",
            key=source.get("name", ""),
            required=required or agent_required,
            allow_empty=agent_required and not required,
            description=_trim(source.get("description", "")),
        )
        shape = {
            "type": source.get("type", ""), "items": source.get("items"), "enum": source.get("enum"),
            "minimum": source.get("minimum"), "maximum": source.get("maximum"),
        }
        self._type_param(param, shape, source.get("x-agent-maximum", ""), source.get("x-agent-max-bytes", ""))
        return [param]

    def _body_params(self, source: Mapping[str, Any]) -> list[Param]:
        schema = source.get("schema")
        if schema is None:
            return []
        obj = self._object(schema)
        required = set(obj.get("required") or [])
        body_required = _bool_value(source.get("required"), "body required")
        output: list[Param] = []
        for key in sorted((obj.get("properties") or {})):
            prop = obj["properties"][key]
            shape = self._resolve(prop)
            if shape is not None and shape.get("type") != "array" and (
                shape.get("type") == "object" or shape.get("properties")
            ):
                nested = self._flatten_body(shape, key, body_required)
                if nested:
                    output.extend(nested)
                    continue
            agent_required = _bool_value(prop.get("x-agent-required"), "x-agent-required")
            if _bool_value(prop.get("x-agent-response"), "x-agent-response"):
                if body_required and key in required:
                    raise SpecError(f"body field {key!r} is required but marked x-agent-response")
                continue
            name, exposed = _agent_name(prop.get("x-agent"), key)
            if not exposed:
                if source.get("required") and key in required:
                    raise SpecError(f"body field {key!r} is required but not exposed with x-agent")
                continue
            param = self._body_param(
                name, key, prop, shape,
                bool(body_required and key in required) or agent_required,
                agent_required and key not in required,
            )
            output.append(param)
        return output

    def _flatten_body(self, obj: Mapping[str, Any], prefix: str, body_required: bool) -> list[Param]:
        required = set(obj.get("required") or [])
        output: list[Param] = []
        for key in sorted((obj.get("properties") or {})):
            prop = obj["properties"][key]
            path = f"{prefix}.{key}"
            shape = self._resolve(prop)
            if shape is not None and shape.get("type") != "array" and (
                shape.get("type") == "object" or shape.get("properties")
            ):
                nested = self._flatten_body(shape, path, body_required)
                if nested:
                    output.extend(nested)
                    continue
            agent_required = _bool_value(prop.get("x-agent-required"), "x-agent-required")
            if _bool_value(prop.get("x-agent-response"), "x-agent-response"):
                if body_required and key in required:
                    raise SpecError(f"body field {path!r} is required but marked x-agent-response")
                continue
            name, exposed = _agent_name(prop.get("x-agent"), key)
            if not exposed:
                if body_required and key in required:
                    raise SpecError(f"body field {path!r} is required but not exposed with x-agent")
                continue
            output.append(self._body_param(
                name, path, prop, shape,
                bool(body_required and key in required) or agent_required,
                agent_required and key not in required,
            ))
        return output

    def _body_param(
        self, name: str, key: str, prop: Mapping[str, Any], shape: Mapping[str, Any] | None,
        required: bool, allow_empty: bool,
    ) -> Param:
        param = Param(name, "body", "", key=key, required=required, allow_empty=allow_empty,
                      description=_trim(prop.get("description", "")))
        self._type_param(param, shape, prop.get("x-agent-maximum", ""), prop.get("x-agent-max-bytes", ""))
        return param

    def _type_param(self, param: Param, shape: Mapping[str, Any] | None, agent_max: Any, agent_max_bytes: Any) -> None:
        agent_max = _extension_text(agent_max, "x-agent-maximum")
        agent_max_bytes = _extension_text(agent_max_bytes, "x-agent-max-bytes")
        if shape is None:
            raise SpecError("unsupported type ''")
        kind = shape.get("type", "")
        if kind in {"string", "integer", "number", "boolean"}:
            param.type = kind
            if kind == "string":
                param.enum = _enum_strings(shape.get("enum"))
        elif kind == "array":
            items = self._resolve(shape.get("items"))
            if items and items.get("type") == "string":
                param.type = "string_list"
                param.enum = _enum_strings(items.get("enum"))
            elif items and items.get("type") == "integer":
                param.type = "integer_list"
            else:
                raise SpecError("only arrays of strings or integers are supported")
        else:
            raise SpecError(f"unsupported type {kind!r}")
        if param.type in {"string", "string_list"}:
            if agent_max_bytes:
                limit = _positive_int(agent_max_bytes, "x-agent-max-bytes", MAX_AGENT_STRING_BYTES)
                param.max_bytes = limit
        elif agent_max_bytes:
            raise SpecError("x-agent-max-bytes applies to strings only")
        if param.type == "integer":
            minimum, maximum = shape.get("minimum"), shape.get("maximum")
            if minimum is not None or maximum is not None or agent_max:
                lower = int(minimum) if minimum is not None else 0
                upper = int(maximum) if maximum is not None else MAX_DEFAULT_INTEGER
                if agent_max:
                    limit = _integer(agent_max, "x-agent-maximum")
                    if limit < lower or limit > upper:
                        raise SpecError(f"x-agent-maximum {agent_max!r} must be an integer within the API bounds")
                    upper = limit
                param.minimum, param.maximum = lower, upper
        elif param.type in {"string_list", "integer_list"}:
            if agent_max:
                param.max_items = _positive_int(agent_max, "x-agent-maximum", 100)
        elif agent_max:
            raise SpecError("x-agent-maximum applies to integers and lists only")

    def _result(self, responses: Mapping[str, Any], meta: Mapping[str, Any]) -> Result:
        body = None
        for status in ("200", "201", "202"):
            response = responses.get(status)
            if isinstance(response, Mapping) and response.get("schema") is not None:
                body = response["schema"]
                break
        if body is None:
            raise SpecError("no success response schema")
        top = self._resolve(body)
        if top is None:
            raise SpecError("response schema is empty")
        if "root" in meta and meta["root"] is not None:
            root = meta["root"]
            if not isinstance(root, str):
                raise SpecError("x-agent root must be a string or null")
        else:
            root = "data" if top.get("type") == "object" and "data" in (top.get("properties") or {}) else ""
        max_items = meta.get("max_items") or 0
        if type(max_items) is not int:
            raise SpecError("x-agent max_items must be an integer")
        output = Result(root=root, max_items=max_items)
        parent = top
        prefix = ""
        target: Mapping[str, Any] | None = top
        segments = root.split(".") if root else []
        for index, key in enumerate(segments):
            props = target.get("properties") if target else None
            if not target or target.get("type") != "object" or not props or key not in props:
                raise SpecError(f"response has no {root!r}")
            if index == len(segments) - 1:
                parent = target
                break
            prefix = f"{prefix}.{key}" if prefix else key
            target = self._resolve(props[key])
        if segments:
            parent_props = parent.get("properties") or {}
            target = self._resolve(parent_props[segments[-1]])
        if target and target.get("type") == "array":
            output.list_result = True
            target = self._resolve(target.get("items"))
        if not target or target.get("type") != "object":
            raise SpecError(f"response {root!r} is not an object or a list of objects")
        output.fields = self._fields(target, "", output.list_result)
        if not output.fields:
            raise SpecError(f"response {root!r} exposes no fields; tag them with x-agent")
        if root:
            siblings = {key: value for key, value in (parent.get("properties") or {}).items() if key != segments[-1]}
            envelope = {"type": "object", "properties": siblings}
            meta_prefix = f"{prefix}." if prefix else ""
            output.meta = self._fields(envelope, meta_prefix, False)
        return output

    def _fields(self, obj: Mapping[str, Any], prefix: str, is_list: bool) -> list[Field]:
        output: list[Field] = []
        for key in sorted((obj.get("properties") or {})):
            raw = obj["properties"][key]
            if not isinstance(raw, Mapping):
                raw = {}
            name, exposed = _agent_name(raw.get("x-agent"), key)
            agent_detail = _bool_value(raw.get("x-agent-detail"), "x-agent-detail")
            if not exposed:
                if agent_detail:
                    raise SpecError(f"field {prefix + key!r}: x-agent-detail needs x-agent")
                continue
            if is_list and agent_detail:
                continue
            source = prefix + key
            max_runes = 0
            max_runes_ext = _extension_text(raw.get("x-agent-max-runes", ""), "x-agent-max-runes")
            if max_runes_ext:
                max_runes = _positive_int(max_runes_ext, "x-agent-max-runes", MAX_AGENT_FIELD_RUNES)
            prop = self._resolve(raw)
            if prop is None:
                raise SpecError(f"field {source!r}: schema is empty")
            kind = prop.get("type", "")
            if kind in _SCALARS:
                if max_runes and kind != "string":
                    raise SpecError(f"field {source!r}: x-agent-max-runes applies to strings")
                output.append(Field(source, as_name=name, max_runes=max_runes))
            elif kind == "array":
                items = self._resolve(prop.get("items"))
                if items and items.get("properties"):
                    if max_runes:
                        raise SpecError(f"field {source!r}: x-agent-max-runes applies to strings")
                    nested = self._fields(items, "", is_list)
                    if not nested:
                        raise SpecError(f"field {source!r}: list items expose no fields")
                    if any(field.items for field in nested):
                        raise SpecError(f"field {source!r}: list items cannot hold lists of objects")
                    output.append(Field(source, as_name=name, items=nested))
                    continue
                if not items or items.get("type") not in _SCALARS:
                    raise SpecError(f"field {source!r}: only lists of scalars or of objects with x-agent fields are projected")
                if max_runes and items.get("type") != "string":
                    raise SpecError(f"field {source!r}: x-agent-max-runes applies to strings")
                output.append(Field(source, as_name=name, max_runes=max_runes))
            elif prop.get("properties"):
                if max_runes:
                    raise SpecError(f"field {source!r}: x-agent-max-runes applies to strings")
                if name != key:
                    raise SpecError(f"field {source!r}: objects are flattened, so name their fields instead")
                nested = self._fields(prop, source + ".", is_list)
                if not nested:
                    raise SpecError(f"field {source!r}: object exposes no fields")
                output.extend(nested)
            elif raw.get("x-agent-keys", ""):
                for item in raw["x-agent-keys"].split("|"):
                    item = item.strip()
                    if item:
                        if "." in item:
                            output.append(Field(source, map_key=item, as_name=item))
                        else:
                            output.append(Field(source + "." + item, as_name=item))
            else:
                raise SpecError(f"field {source!r}: free-form object needs x-agent-keys")
        return output

    def _resolve(self, schema: Any, depth: int = 0) -> Mapping[str, Any] | None:
        if schema is None:
            return None
        if not isinstance(schema, Mapping):
            raise SpecError("schema must be an object")
        if depth > MAX_SCHEMA_DEPTH:
            raise SpecError("schema nesting is too deep")
        ref = schema.get("$ref", "")
        if ref:
            name = ref.removeprefix("#/definitions/")
            definition = self.definitions.get(name)
            if definition is None:
                raise SpecError(f"undefined schema {ref!r}")
            return self._resolve(definition, depth + 1)
        all_of = schema.get("allOf") or []
        if not all_of:
            return schema
        merged: dict[str, Any] = {"type": schema.get("type", ""), "description": schema.get("description", ""), "properties": dict(schema.get("properties") or {})}
        for part in all_of:
            resolved = self._resolve(part, depth + 1)
            if resolved is None:
                continue
            if not merged["type"] or (merged["type"] == "object" and resolved.get("type")):
                merged["type"] = resolved.get("type", "")
            for key in ("items", "enum"):
                if resolved.get(key) is not None:
                    merged[key] = resolved[key]
            merged.setdefault("required", []).extend(resolved.get("required") or [])
            properties = merged.setdefault("properties", {})
            for key, prop in (resolved.get("properties") or {}).items():
                properties[key] = _overlay(properties.get(key), prop)
        if not merged["properties"]:
            merged.pop("properties")
        return merged

    def _object(self, schema: Any) -> Mapping[str, Any]:
        resolved = self._resolve(schema)
        if not resolved or resolved.get("type") != "object":
            raise SpecError("body is not an object")
        return resolved


def from_spec(document: bytes | str | Mapping[str, Any]) -> list[Operation]:
    """Compile annotated operations in Swagger 2.0 JSON into Python contracts."""
    try:
        if isinstance(document, bytes):
            source = json.loads(document.decode("utf-8"))
        elif isinstance(document, str):
            source = json.loads(document)
        else:
            source = document
    except (UnicodeError, json.JSONDecodeError, TypeError) as exc:
        raise SpecError(f"parse swagger document: {exc}") from exc
    if not isinstance(source, Mapping):
        raise SpecError("parse swagger document: top-level JSON value must be an object")
    try:
        return _Compiler(source).compile()
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        if isinstance(exc, SpecError):
            raise
        raise SpecError(str(exc)) from exc


def _overlay(base: Any, override: Any) -> Any:
    if base is None:
        return override
    if not isinstance(override, Mapping):
        return override
    output = dict(override)
    if output.get("x-agent") is None:
        output["x-agent"] = base.get("x-agent") if isinstance(base, Mapping) else None
    if not output.get("x-agent-keys"):
        output["x-agent-keys"] = base.get("x-agent-keys", "") if isinstance(base, Mapping) else ""
    output["x-agent-detail"] = bool(output.get("x-agent-detail")) or bool(
        base.get("x-agent-detail") if isinstance(base, Mapping) else False
    )
    return output


def _agent_name(value: Any, fallback: str) -> tuple[str, bool]:
    if value is None:
        return "", False
    if isinstance(value, bool):
        return fallback, value
    if isinstance(value, str):
        if not value:
            raise SpecError("x-agent needs a name")
        return value, True
    raise SpecError("x-agent must be true or a name")


def _gin_route(base_path: Any, path: str, catch_all: Any) -> str:
    if not isinstance(base_path, str) or not isinstance(path, str) or not isinstance(catch_all, str):
        raise SpecError("basePath, path, and catch_all must be strings")
    segments = path.split("/")
    for index, segment in enumerate(segments):
        if segment.startswith("{") and segment.endswith("}"):
            name = segment[1:-1]
            if name == catch_all:
                if index != len(segments) - 1:
                    raise SpecError(f"catch_all {catch_all!r} must be the last path segment")
                segments[index] = "*" + name
            else:
                segments[index] = ":" + name
    route = base_path.rstrip("/") + "/".join(segments)
    if catch_all and not route.endswith("/*" + catch_all):
        raise SpecError(f"catch_all {catch_all!r} is not a path segment")
    return route


def _nullable_string(value: Any, label: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise SpecError(f"x-agent {label} must be a string")
    return value


def _trim(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _bool_value(value: Any, label: str) -> bool:
    if value is None:
        return False
    if not isinstance(value, bool):
        raise SpecError(f"{label} must be a boolean")
    return value


def _integer(value: Any, extension: str) -> int:
    try:
        if isinstance(value, bool):
            raise ValueError
        if isinstance(value, int):
            return value
        if isinstance(value, str) and re.fullmatch(r"[+-]?[0-9]+", value):
            return int(value)
    except (ValueError, OverflowError):
        pass
    raise SpecError(f"{extension} {value!r} must be an integer")


def _extension_text(value: Any, extension: str) -> str:
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise SpecError(f"{extension} must be a string")
    return value


def _positive_int(value: Any, extension: str, maximum: int) -> int:
    result = _integer(value, extension)
    if not 1 <= result <= maximum:
        if extension == "x-agent-max-bytes":
            raise SpecError(f"{extension} {value!r} must be an integer from 1 to {maximum}")
        if extension == "x-agent-max-runes":
            raise SpecError(f"{extension} {value!r} must be an integer from 1 to {maximum}")
        raise SpecError(f"{extension} {value!r} must be between 1 and {maximum} items")
    return result


def _enum_strings(values: Any) -> list[str]:
    if not values:
        return []
    output = []
    for value in values:
        if value is True:
            output.append("true")
        elif value is False:
            output.append("false")
        else:
            output.append(str(value))
    return output
