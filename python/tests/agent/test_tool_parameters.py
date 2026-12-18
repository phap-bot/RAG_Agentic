import unittest
from decimal import Decimal

from rag_agentic.agent.tool_parameters import (
    cast_parameters,
    format_validation_errors,
    normalize_tool_arguments,
    validate_parameters,
)


class ToolParameterTests(unittest.TestCase):
    def test_casts_common_llm_scalar_and_array_types(self):
        schema = {"properties": {
            "enabled": {"type": "boolean"},
            "count": {"type": "integer"},
            "score": {"type": "number"},
            "label": {"type": "string"},
            "paths": {"type": "array"},
        }}
        actual = cast_parameters({
            "enabled": "YES",
            "count": "9223372036854775807",
            "score": "1.25",
            "label": False,
            "paths": '["a", 2]',
        }, schema)
        self.assertEqual(True, actual["enabled"])
        self.assertEqual(2**63 - 1, actual["count"])
        self.assertEqual(1.25, actual["score"])
        self.assertEqual("false", actual["label"])
        self.assertEqual(["a", 2], actual["paths"])

    def test_array_fallback_and_malformed_array_are_distinct(self):
        schema = {"properties": {"items": {"type": "array"}}}
        self.assertEqual({"items": ["a,b"]}, cast_parameters({"items": "a,b"}, schema))
        self.assertEqual({"items": "[broken"}, cast_parameters({"items": "[broken"}, schema))

    def test_cast_does_not_change_integer_literals_or_unknown_properties(self):
        args = {"id": 9_007_199_254_740_993, "extra": {"keep": True}}
        schema = {"properties": {"id": {"type": "integer"}}}
        self.assertEqual(args, cast_parameters(args, schema))

    def test_numeric_literal_cast_to_string_keeps_decimal_precision(self):
        schema = {"properties": {"id": {"type": "string"}}}
        self.assertEqual(
            {"id": "9007199254740993.25"},
            cast_parameters({"id": Decimal("9007199254740993.25")}, schema),
        )
        self.assertEqual({"id": "1"}, cast_parameters({"id": 1.0}, schema))

    def test_mcp_proxy_arguments_can_preserve_nested_decimal_literals(self):
        exact = Decimal("9007199254740993.25")
        arguments = {"arguments": {"amount": exact}, "tool_ref": "ref"}
        normalized = normalize_tool_arguments(arguments, preserve_keys=frozenset({"arguments"}))
        self.assertIs(exact, normalized["arguments"]["amount"])
        self.assertEqual("ref", normalized["tool_ref"])

    def test_validation_checks_required_types_enum_bounds_and_unicode_length(self):
        schema = {
            "required": ["mode", "name"],
            "properties": {
                "mode": {"type": "string", "enum": ["safe", "fast"]},
                "name": {"type": "string", "minLength": 2, "maxLength": 3},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
            },
        }
        errors = validate_parameters({"mode": "unsafe", "name": "😀", "count": 8}, schema)
        self.assertEqual(3, len(errors))
        formatted = format_validation_errors(errors)
        self.assertIn("must be one of [safe, fast]", formatted)
        self.assertIn("at least 2 characters", formatted)
        self.assertIn("must be <= 5", formatted)
        self.assertIn(
            "required parameter 'name' is missing",
            format_validation_errors(validate_parameters({"mode": "safe"}, schema)),
        )

    def test_unknown_fields_are_allowed_and_boolean_is_not_integer(self):
        schema = {"properties": {
            "count": {"type": "integer"},
            "enabled": {"type": "boolean"},
        }}
        errors = validate_parameters({"count": True, "enabled": 1, "extra": "ok"}, schema)
        self.assertEqual(2, len(errors))
        self.assertIn("should be type 'integer'", errors[0].message)
        self.assertIn("should be type 'boolean'", errors[1].message)


if __name__ == "__main__":
    unittest.main()
