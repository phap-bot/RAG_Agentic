import pytest

from rag_agentic.searchutil import strip_markdown_images


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("before ![a](images/a.png) after", "before  after"),
        (r'![a](images/a.png "阶段 1) 结果")', ""),
        ("See figure: ![fig](resource://x) below.", "See figure:  below."),
        (r"\![a](images/a.png) kept", r"\![a](images/a.png) kept"),
        (r"![a](images/a\(1\).png)", ""),
        ("![a](<https://example.test/path(a)>) keep", " keep"),
        ("not an image ![broken](url and prose", "not an image ![broken](url and prose"),
        ("![a](x) + ![b](y)", " + "),
    ],
)
def test_strip_markdown_images_matches_go_scanner(value, expected):
    assert strip_markdown_images(value) == expected

