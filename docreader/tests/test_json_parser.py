import json
import unittest

from docreader.parser.json_parser import (
    JSONParser,
    json_to_markdown,
    validate_json_content,
)
from docreader.parser.parser import Parser
from docreader.parser.registry import BUILTIN_ENGINE, registry


def _blocks(markdown: str) -> list[dict]:
    parts = markdown.split("```json\n")[1:]
    return [json.loads(part.rsplit("\n```", 1)[0]) for part in parts]


class JSONParserTest(unittest.TestCase):
    def test_validation_accepts_bom_and_reports_contract_errors(self):
        validate_json_content(b"\xef\xbb\xbf{\"ok\": true}")
        with self.assertRaisesRegex(ValueError, "empty JSON content"):
            validate_json_content(b"\xef\xbb\xbf")
        with self.assertRaisesRegex(ValueError, "invalid JSON content"):
            validate_json_content(b"{not-json}")
        with self.assertRaisesRegex(ValueError, "invalid JSON content"):
            validate_json_content(b"  \n\t")
        with self.assertRaisesRegex(ValueError, "invalid JSON content"):
            validate_json_content(b"NaN")

    def test_small_payload_is_one_fenced_block_and_arrays_are_indexed(self):
        markdown = json_to_markdown(b'{"items":["a","b"],"enabled":true}')
        self.assertEqual(1, markdown.count("```json"))
        self.assertEqual(
            {"enabled": True, "items": {"0": "a", "1": "b"}},
            _blocks(markdown)[0],
        )

    def test_primitive_and_empty_array_inputs_are_supported(self):
        self.assertEqual({"0": 1, "1": 2}, _blocks(json_to_markdown(b"[1, 2]"))[0])
        self.assertIn("hello", json_to_markdown(b'"hello"'))
        self.assertIn("42", json_to_markdown(b"42"))
        self.assertIn("null", json_to_markdown(b"null"))
        self.assertIn("{}", json_to_markdown(b"[]"))

    def test_special_characters_match_go_readable_json(self):
        markdown = json_to_markdown(b'{"html":"<div>&</div>"}')
        self.assertIn('"html": "<div>&</div>"', markdown)
        self.assertEqual({"html": "<div>&</div>"}, _blocks(markdown)[0])

    def test_numbers_keep_their_lexical_form(self):
        markdown = json_to_markdown(
            b'{"order_id":12345678901234567890,"big":9007199254740993,'
            b'"price":1.50,"ratio":1e5}'
        )
        self.assertIn('"order_id": 12345678901234567890', markdown)
        self.assertIn('"big": 9007199254740993', markdown)
        self.assertIn('"price": 1.50', markdown)
        self.assertIn('"ratio": 1e5', markdown)

    def test_large_payload_splits_into_valid_blocks_with_paths(self):
        payload = {
            "alpha": {"value": "a" * 900},
            "beta": {"value": "b" * 900},
            "gamma": {"value": "c" * 900},
        }
        blocks = _blocks(json_to_markdown(json.dumps(payload).encode()))
        self.assertGreater(len(blocks), 1)
        self.assertEqual({"alpha", "beta", "gamma"}, set().union(*(block.keys() for block in blocks)))
        for block in blocks:
            for value in block.values():
                self.assertIsInstance(value, dict)
                self.assertIn("value", value)

    def test_recursive_split_keeps_full_nested_path_in_each_block(self):
        payload = {"config": {"database": {f"field_{i}": "x" * 350 for i in range(20)}}}
        blocks = _blocks(json_to_markdown(json.dumps(payload).encode()))
        self.assertGreater(len(blocks), 1)
        for block in blocks:
            self.assertIn("config", block)
            self.assertIn("database", block["config"])

    def test_registry_and_facade_use_json_parser(self):
        self.assertIs(registry.get_parser_class(BUILTIN_ENGINE, "json"), JSONParser)
        result = Parser().parse_file("settings.json", "json", b'{"answer":42}')
        self.assertIn('"answer": 42', result.content)


if __name__ == "__main__":
    unittest.main()
