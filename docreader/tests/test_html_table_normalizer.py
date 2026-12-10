import unittest

from docreader.parser.html_table_normalizer import (
    normalize_html_tables,
    strip_html_layout_attrs,
)


class HTMLTableNormalizerTest(unittest.TestCase):
    def test_styled_table_converts_to_gfm_and_preserves_context(self):
        source = (
            "# Report\n\n"
            '<table><tr><td style="text-align:center;">Metric</td>'
            '<td style="text-align:right;">Value</td></tr>'
            '<tr><td>Revenue</td><td>10</td></tr></table>\n\nEnd.'
        )
        result = normalize_html_tables(source)
        self.assertNotIn("<table", result)
        self.assertNotIn("text-align", result)
        self.assertIn("| --- | --- |", result)
        self.assertIn("# Report", result)
        self.assertIn("End.", result)

    def test_no_html_table_is_unchanged(self):
        source = "# Title\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"
        self.assertEqual(source, normalize_html_tables(source))

    def test_span_one_remains_convertible(self):
        source = (
            '<table><tr><td rowspan="1" colspan="1">Metric</td>'
            "<td rowspan=1 colspan = 1>Value</td></tr></table>"
        )
        result = normalize_html_tables(source)
        self.assertNotIn("<table", result)
        self.assertIn("| --- | --- |", result)

    def test_real_spans_keep_html_and_split_rows(self):
        source = (
            '<table><tr><td colspan="6" style="text-align:center;">Total</td></tr>'
            '<tr><td rowspan="3">A</td><td>1</td></tr>'
            '<tr><td rowspan = 2>B</td><td>2</td></tr></table>'
        )
        result = normalize_html_tables(source)
        self.assertIn("<table", result)
        self.assertIn('colspan="6"', result)
        self.assertIn('rowspan="3"', result)
        self.assertEqual(3, result.count("\n<tr"))
        self.assertTrue(result.endswith("</table>\n\n"))
        self.assertNotIn("text-align", result)

    def test_br_and_nested_lists_use_html_fallback(self):
        for cell in ("<br/>", "<ul><li>a</li><li>b</li></ul>"):
            with self.subTest(cell=cell):
                result = normalize_html_tables(
                    f"<table><tr><td>{cell}</td><td>x</td></tr>"
                    "<tr><td>c</td><td>d</td></tr></table>"
                )
                self.assertIn("<table", result)
                self.assertEqual(2, result.count("\n<tr"))

    def test_single_column_and_images_convert_without_escaping(self):
        result = normalize_html_tables(
            '<table><tr><td><img src="local://images/profile.png" '
            'alt="profile"/></td></tr></table>'
        )
        self.assertNotIn("<table", result)
        self.assertIn("![profile](local://images/profile.png)", result)

        result = normalize_html_tables(
            "<table><tr><td>![cover](local://images/cover.png)</td>"
            "<td>Note</td></tr></table>"
        )
        self.assertNotIn(r"!\[", result)
        self.assertIn("![cover](local://images/cover.png)", result)

    def test_fenced_table_is_untouched(self):
        source = "Example:\n\n```html\n<table><tr><td>a</td></tr></table>\n```\n"
        self.assertEqual(source, normalize_html_tables(source))

    def test_span_table_normalization_is_idempotent(self):
        source = "<table><tr><td colspan=\"6\">Total</td></tr></table>"
        once = normalize_html_tables(source)
        self.assertEqual(once, normalize_html_tables(once))

    def test_layout_attribute_removal_preserves_semantic_values_and_text(self):
        source = (
            "<td colspan=\"2\" title='example class=important' "
            'style="color:red">A &amp; B<!-- class=example --></td>'
        )

        result = strip_html_layout_attrs(source)

        for expected in (
            "title=\"example class=important\"",
            'colspan="2"',
            "A &amp; B",
            "<!-- class=example -->",
        ):
            self.assertIn(expected, result)
        self.assertNotIn("style=", result)


if __name__ == "__main__":
    unittest.main()
