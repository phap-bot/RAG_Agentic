import codecs

import pytest

from rag_agentic.application import csv_document_parser as parser
from rag_agentic.application.csv_document_parser import (
    CSVMarkdownTooLargeError,
    csv_to_markdown,
)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (b"name,qty\npen,2\n", "| name | qty |\n| --- | --- |\n| pen | 2 |\n"),
        (
            b"name,qty,note\npen,2\nink,1,blue\n",
            "| name | qty | note |\n| --- | --- | --- |\n"
            "| pen | 2 |  |\n| ink | 1 | blue |\n",
        ),
        (
            b"name,qty\npen,2,spare\n",
            "| name | qty |  |\n| --- | --- | --- |\n| pen | 2 | spare |\n",
        ),
        (
            b"expr,means\n\"a|b\",a or b\n",
            "| expr | means |\n| --- | --- |\n| a\\|b | a or b |\n",
        ),
        (
            b'name,address\nAnn,"1 Main St\r\nSpringfield"\n',
            "| name | address |\n| --- | --- |\n"
            "| Ann | 1 Main St<br />Springfield |\n",
        ),
        (b"", ""),
        (b"\xef\xbb\xbfname,qty\npen,2\n", "| name | qty |\n| --- | --- |\n| pen | 2 |\n"),
    ],
)
def test_csv_to_markdown_matches_simple_reader(content, expected):
    assert csv_to_markdown(content) == expected


def test_csv_to_markdown_preserves_backslash_before_pipe():
    assert csv_to_markdown(b"expr,note\na\\|b,literal\n") == (
        "| expr | note |\n| --- | --- |\n| a\\\\\\|b | literal |\n"
    )


@pytest.mark.parametrize(
    "content",
    [
        "姓名,城市\n张三,北京\n".encode("gb18030"),
        codecs.BOM_UTF16_LE + "姓名,城市\n张三,北京\n".encode("utf-16-le"),
        codecs.BOM_UTF16_BE + "姓名,城市\n张三,北京\n".encode("utf-16-be"),
    ],
)
def test_csv_to_markdown_decodes_legacy_and_utf16_text(content):
    assert csv_to_markdown(content) == (
        "| 姓名 | 城市 |\n| --- | --- |\n| 张三 | 北京 |\n"
    )


def test_csv_to_markdown_enforces_output_limit_before_render(monkeypatch):
    monkeypatch.setattr(parser, "MAX_CSV_MARKDOWN_BYTES", 64)
    content = (b"x\n" * 30) + (b"," * 30) + b"x\n"

    with pytest.raises(CSVMarkdownTooLargeError, match="reduce the number of rows or columns"):
        csv_to_markdown(content)
