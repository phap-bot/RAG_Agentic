import unittest

from docreader.parser.csv_parser import CSVParser, csv_to_markdown
from docreader.parser.parser import Parser
from docreader.parser.registry import BUILTIN_ENGINE, registry


class CSVParserTest(unittest.TestCase):
    def test_basic_table_matches_go_markdown_shape(self):
        self.assertEqual(
            "| name | score |\n| --- | --- |\n| Alice | 10 |\n| Bob | 20 |\n",
            csv_to_markdown(b"name,score\nAlice,10\nBob,20\n"),
        )

    def test_quotes_and_leading_spaces_are_parsed(self):
        result = csv_to_markdown(
            b' name,description\n Alice,"hello, world"\n"Bob", "quoted"\n'
        )
        self.assertEqual(
            "| name | description |\n"
            "| --- | --- |\n"
            "| Alice | hello, world |\n"
            "| Bob | quoted |\n",
            result,
        )

    def test_lazy_quotes_accepts_quote_in_unquoted_field(self):
        result = csv_to_markdown(b"name,note\nAlice,said \"hello\"\n")
        self.assertIn('| Alice | said "hello" |', result)

    def test_empty_input_returns_empty_markdown(self):
        self.assertEqual("", csv_to_markdown(b""))

    def test_blank_lines_are_ignored(self):
        self.assertEqual(
            "| name | score |\n| --- | --- |\n| Alice | 10 |\n",
            csv_to_markdown(b"\nname,score\n\nAlice,10\n"),
        )

    def test_ragged_rows_expand_to_widest_row_and_escape_cells(self):
        self.assertEqual(
            "| a | b |  |\n"
            "| --- | --- | --- |\n"
            "| one\\|two | line<br />break |  |\n"
            "| x | y | z |\n",
            csv_to_markdown(b'a,b\n"one|two","line\nbreak"\nx,y,z\n'),
        )

    def test_output_limit_rejects_expanded_tables_before_render(self):
        data = b"x\nx\n" + b",".join([b""] * 40 + [b"x"]) + b"\n"
        with self.assertRaisesRegex(ValueError, "would render beyond the limit"):
            csv_to_markdown(data, limit=80)

    def test_inconsistent_field_count_is_padded_like_go(self):
        self.assertEqual(
            "| name | score |\n| --- | --- |\n| Alice | 10 |\n| Bob |  |\n",
            csv_to_markdown(b"name,score\nAlice,10\nBob\n"),
        )

    def test_registry_and_facade_use_builtin_csv_parser(self):
        self.assertIs(registry.get_parser_class(BUILTIN_ENGINE, "csv"), CSVParser)
        self.assertIs(registry.get_parser_class("", "csv"), CSVParser)
        result = Parser().parse_file("scores.csv", "csv", b"name,score\nAlice,10\n")
        self.assertEqual(
            "| name | score |\n| --- | --- |\n| Alice | 10 |\n",
            result.content,
        )


if __name__ == "__main__":
    unittest.main()
