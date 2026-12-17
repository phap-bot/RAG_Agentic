from rag_agentic.application.html_table_normalizer import normalize_html_tables


def test_styled_table_converts_to_markdown_and_preserves_context():
    source = (
        "# Report\n\n<table><tr><td style='text-align:center'>Metric</td>"
        "<td style='text-align:right'>Value</td></tr><tr><td>Revenue</td>"
        "<td>10</td></tr></table>\n\nEnd."
    )
    normalized = normalize_html_tables(source)
    assert "<table" not in normalized
    assert "text-align" not in normalized
    assert "| --- | --- |" in normalized
    assert "| Metric | Value |" in normalized
    assert "Revenue" in normalized and "10" in normalized
    assert normalized.startswith("# Report\n\n")
    assert normalized.endswith("\n\nEnd.")


def test_input_without_html_table_is_unchanged():
    source = "# Title\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"
    assert normalize_html_tables(source) == source


def test_span_values_one_remain_convertible():
    source = (
        '<table><tr><td rowspan="1" colspan="1">A</td><td rowspan=1>B</td></tr>'
        "<tr><td>C</td><td>D</td></tr></table>"
    )
    normalized = normalize_html_tables(source)
    assert "<table" not in normalized
    assert "| --- | --- |" in normalized
    assert all(value in normalized for value in ("A", "B", "C", "D"))


def test_real_spans_keep_structure_but_strip_layout_and_split_rows():
    source = (
        '<table><tr><td colspan="6" style="text-align:center">Total</td></tr>'
        '<tr><td rowspan="3" class="x">A</td><td width="80">1</td></tr>'
        "<tr><td>2</td></tr></table>"
    )
    normalized = normalize_html_tables(source)
    assert "<table" in normalized
    assert 'colspan="6"' in normalized and 'rowspan="3"' in normalized
    assert "style=" not in normalized and "class=" not in normalized and "width=" not in normalized
    assert normalized.count("\n<tr") == 3
    assert normalized.startswith("\n\n<table")
    assert normalized.endswith("</table>\n\n")


def test_cell_breaks_keep_html_table_and_make_rows_splittable():
    source = (
        "<table><tr><td>metric<br/>name</td></tr>"
        "<tr><td>value<br>unit</td></tr></table>"
    )
    normalized = normalize_html_tables(source)
    assert "<table" in normalized
    assert normalized.count("\n<tr") == 2
    assert "metric<br/>name" in normalized


def test_nested_list_falls_back_to_split_friendly_html():
    source = "<table><tr><td><ul><li>a</li><li>b</li></ul></td></tr><tr><td>x</td></tr></table>"
    normalized = normalize_html_tables(source)
    assert "<table" in normalized
    assert normalized.count("\n<tr") == 2


def test_single_column_and_images_convert_to_gfm():
    source = (
        '<table><tr><td><img src="local://images/profile.png" alt="profile"/>'
        "</td></tr><tr><td>chapter 1</td></tr></table>"
    )
    normalized = normalize_html_tables(source)
    assert "<table" not in normalized
    assert "| --- |" in normalized
    assert "![profile](local://images/profile.png)" in normalized
    assert "chapter 1" in normalized


def test_markdown_image_syntax_in_cell_is_not_escaped():
    source = (
        "<table><tr><td>![cover](local://images/cover.png)</td>"
        "<td>description</td></tr></table>"
    )
    normalized = normalize_html_tables(source)
    assert "!\\[" not in normalized
    assert "![cover](local://images/cover.png)" in normalized


def test_tables_in_fenced_code_are_unchanged():
    source = "```html\n<table><tr><td>a</td></tr></table>\n```\n"
    assert normalize_html_tables(source) == source


def test_span_fallback_is_idempotent_and_preserves_semantic_text():
    source = (
        '<table><tr><td colspan="2" class="layout" title="class=important" '
        'style="color:red">Set width=80 and keep style=&quot;red&quot;.</td></tr>'
        "</table>"
    )
    once = normalize_html_tables(source)
    assert normalize_html_tables(once) == once
    assert 'colspan="2"' in once
    assert 'title="class=important"' in once
    assert "class=layout" not in once and "style=\"color:red\"" not in once
    assert "Set width=80 and keep" in once
