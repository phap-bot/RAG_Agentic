import codecs

import pytest

from rag_agentic.application.simple_text_parser import decode_text_content


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("中文内容，测试".encode("gb18030"), "中文内容，测试"),
        ("# 标题\n\n正文".encode("gbk"), "# 标题\n\n正文"),
        (
            codecs.BOM_UTF16_LE + "Hello 世界".encode("utf-16-le"),
            "Hello 世界",
        ),
        (
            codecs.BOM_UTF16_BE + "Hello 世界".encode("utf-16-be"),
            "Hello 世界",
        ),
        (b"caf\xe9 \x81 menu", "café \x81 menu"),
        (
            b"\x93Quoted\x94 text \x96 costs 5 \x80.",
            "\u201cQuoted\u201d text \u2013 costs 5 \u20ac.",
        ),
        (b"plain UTF-8 \xe6\x96\x87\xe6\x9c\xac", "plain UTF-8 文本"),
        (b"\xef\xbb\xbf# Title\n", "\ufeff# Title\n"),
    ],
)
def test_decode_text_content_matches_go_textencoding(content, expected):
    assert decode_text_content(content) == expected


def test_decode_text_content_rejects_non_bytes():
    with pytest.raises(TypeError, match="must be bytes"):
        decode_text_content("text")
