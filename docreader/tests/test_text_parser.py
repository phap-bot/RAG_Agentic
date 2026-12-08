import unittest

from docreader.parser.parser import Parser
from docreader.parser.registry import registry
from docreader.parser.text_parser import TextParser


TEXT_BYTES = "First line\n第二行\n".encode("utf-8")


class TextParserTest(unittest.TestCase):
    def test_plain_text_is_returned_without_transformation(self):
        document = TextParser(file_name="notes.txt", file_type="txt").parse_into_text(
            TEXT_BYTES
        )

        self.assertEqual("First line\n第二行\n", document.content)
        self.assertFalse(document.images)

    def test_empty_content_remains_empty(self):
        document = TextParser(file_name="empty.text", file_type="text").parse_into_text(
            b""
        )

        self.assertEqual("", document.content)

    def test_registry_routes_txt_and_text(self):
        for extension in ("txt", ".TXT", "text"):
            with self.subTest(extension=extension):
                self.assertIs(registry.get_parser_class("", extension), TextParser)

    def test_parser_facade_preserves_plain_text(self):
        document = Parser().parse_file("notes.txt", "txt", TEXT_BYTES)

        self.assertEqual("First line\n第二行\n", document.content)

    def test_decodes_legacy_and_utf16_text_like_go(self):
        cases = (
            ("utf-16-le", b"\xff\xfe" + "中文🍎".encode("utf-16-le"), "中文🍎"),
            ("gb18030", "姓名,城市\n张三,北京\n".encode("gb18030"), "姓名,城市\n张三,北京\n"),
            (
                "windows-1252",
                b"\x93Quoted\x94 text \x96 costs 5 \x80.",
                "\u201cQuoted\u201d text \u2013 costs 5 \u20ac.",
            ),
            ("utf-8-bom", b"\xef\xbb\xbftext", "\ufefftext"),
        )
        for label, data, expected in cases:
            with self.subTest(label=label):
                document = TextParser(file_name="notes.txt", file_type="txt").parse_into_text(data)
                self.assertEqual(expected, document.content)


if __name__ == "__main__":
    unittest.main()
