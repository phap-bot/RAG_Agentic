"""Schema driven argument casting and validation for model generated tool calls.

This mirrors the small, intentionally supported JSON Schema subset in
``internal/agent/tools/param_cast.go`` and ``param_validate.go``. Unknown
properties remain allowed because models can include useful extra context.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from typing import Any


@dataclass(frozen=True)
class ParameterValidationError:
    param: str
    message: str


def cast_parameters(
    arguments: Mapping[str, Any], schema: Any, *, preserve_number_literals: bool = False
) -> dict[str, Any]:
    """Safely coerce common LLM type mistakes using declared property types."""
    schema_object = _schema_object(schema)
    properties = schema_object.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return dict(arguments)

    converted = dict(arguments)
    for name, value in arguments.items():
        prop = properties.get(name)
        if not isinstance(prop, Mapping):
            continue
        target = prop.get("type")
        result, changed = _cast_value(value, target, preserve_number_literals)
        if changed:
            converted[name] = result
    return converted


def validate_parameters(
    arguments: Mapping[str, Any], schema: Any
) -> list[ParameterValidationError]:
    """Validate required fields and the schema subset enforced by Go tools."""
    schema_object = _schema_object(schema)
    properties = schema_object.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return []

    errors: list[ParameterValidationError] = []
    required = schema_object.get("required")
    if isinstance(required, list):
        for name in required:
            if isinstance(name, str) and (name not in arguments or arguments[name] is None):
                errors.append(ParameterValidationError(
                    name, f"required parameter '{name}' is missing"
                ))

    for name, value in arguments.items():
        prop = properties.get(name)
        if not isinstance(prop, Mapping) or value is None:
            continue
        target = prop.get("type", "")
        if isinstance(target, str) and target and not _matches_type(value, target):
            errors.append(ParameterValidationError(
                name, f"parameter '{name}' should be type '{target}'"
            ))
            continue

        enum = prop.get("enum")
        if isinstance(enum, list) and enum and not any(_json_equal(value, item) for item in enum):
            errors.append(ParameterValidationError(
                name, f"parameter '{name}' must be one of [{', '.join(_format_enum(item) for item in enum)}]"
            ))

        if target in ("number", "integer") and _is_number(value):
            number = _decimal_number(value)
            minimum = _schema_number(prop.get("minimum"))
            maximum = _schema_number(prop.get("maximum"))
            if number is not None and minimum is not None and number < minimum:
                errors.append(ParameterValidationError(
                    name, f"parameter '{name}' must be >= {_format_number(minimum)}"
                ))
            if number is not None and maximum is not None and number > maximum:
                errors.append(ParameterValidationError(
                    name, f"parameter '{name}' must be <= {_format_number(maximum)}"
                ))

        if target == "string" and isinstance(value, str):
            length = len(value)
            min_length = _schema_number(prop.get("minLength"))
            max_length = _schema_number(prop.get("maxLength"))
            if min_length is not None and length < min_length:
                errors.append(ParameterValidationError(
                    name, f"parameter '{name}' must have at least {int(min_length)} characters"
                ))
            if max_length is not None and length > max_length:
                errors.append(ParameterValidationError(
                    name, f"parameter '{name}' must have at most {int(max_length)} characters"
                ))
    return errors


def format_validation_errors(errors: list[ParameterValidationError]) -> str:
    if not errors:
        return ""
    return "Parameter validation failed: " + "; ".join(item.message for item in errors)


def normalize_tool_arguments(
    arguments: Mapping[str, Any], *, preserve_keys: frozenset[str] = frozenset()
) -> dict[str, Any]:
    """Restore Go's float64 handler contract after literal-aware schema casts."""
    return {
        key: value if key in preserve_keys else _normalize_json_numbers(value)
        for key, value in arguments.items()
    }


def _schema_object(schema: Any) -> Mapping[str, Any]:
    if isinstance(schema, Mapping):
        return schema
    if isinstance(schema, bytes):
        try:
            schema = schema.decode("utf-8")
        except UnicodeDecodeError:
            return {}
    if isinstance(schema, str):
        try:
            parsed = json.loads(schema)
        except (json.JSONDecodeError, TypeError):
            return {}
        return parsed if isinstance(parsed, Mapping) else {}
    return {}


def _cast_value(
    value: Any, target: Any, preserve_number_literals: bool = False
) -> tuple[Any, bool]:
    if target == "array" and isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            if value.lstrip().startswith("["):
                return value, False
            return [value], True
        if isinstance(parsed, list):
            return parsed, True
        return value, False
    if target == "boolean":
        if isinstance(value, str):
            normalized = value.lower()
            if normalized in ("true", "1", "yes"):
                return True, True
            if normalized in ("false", "0", "no"):
                return False, True
        if not isinstance(value, bool) and isinstance(value, (int, float, Decimal)):
            if value == 0:
                return False, True
            if value == 1:
                return True, True
    if target == "integer":
        if isinstance(value, bool):
            return value, False
        if isinstance(value, int):
            return value, False
        if isinstance(value, Decimal) and value.is_finite() and value == value.to_integral_value():
            integer = int(value)
            return (integer, True) if -(2**63) <= integer <= 2**63 - 1 else (value, False)
        if isinstance(value, str):
            try:
                parsed = int(value, 10)
            except ValueError:
                return value, False
            return (parsed, True) if -(2**63) <= parsed <= 2**63 - 1 else (value, False)
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return (int(value), True) if -(2**63) <= value <= 2**63 - 1 else (value, False)
    if target == "number" and isinstance(value, str):
        try:
            parsed = Decimal(value)
        except InvalidOperation:
            return value, False
        if not parsed.is_finite():
            return value, False
        if preserve_number_literals:
            return parsed, True
        # The Go registry decodes the cast JSON number into float64 before the
        # handler sees it. Match that handler contract while rejecting overflow.
        number = float(parsed)
        return (number, True) if math.isfinite(number) else (value, False)
    if target == "string":
        if isinstance(value, bool):
            return ("true" if value else "false"), True
        if isinstance(value, float):
            return _format_float_as_fixed_string(value), True
        if isinstance(value, (int, Decimal)) and not isinstance(value, bool):
            return str(value), True
    return value, False


def _matches_type(value: Any, target: str) -> bool:
    if target == "string":
        return isinstance(value, str)
    if target == "boolean":
        return isinstance(value, bool)
    if target == "number":
        return _is_number(value)
    if target == "integer":
        if not _is_number(value):
            return False
        number = _decimal_number(value)
        return (
            number is not None
            and number == number.to_integral_value()
            and -(2**63) <= number <= 2**63 - 1
        )
    if target == "array":
        return isinstance(value, list)
    if target == "object":
        return isinstance(value, Mapping)
    return True


def _is_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, Decimal))


def _schema_number(value: Any) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return _decimal_number(value)


def _decimal_number(value: Any) -> Decimal | None:
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _json_equal(left: Any, right: Any) -> bool:
    if _is_number(left) and _is_number(right):
        return Decimal(str(left)) == Decimal(str(right))
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _format_enum(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def _format_number(value: Decimal) -> str:
    return str(int(value)) if value == value.to_integral_value() else str(value)


def _format_float_as_fixed_string(value: float) -> str:
    rendered = format(Decimal(repr(value)), "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return rendered


def _normalize_json_numbers(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, list):
        return [_normalize_json_numbers(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _normalize_json_numbers(item) for key, item in value.items()}
    return value
