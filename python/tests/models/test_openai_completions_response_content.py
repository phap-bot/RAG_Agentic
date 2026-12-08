import pytest

from rag_agentic.models.protocols.openai_completions import (
    decode_message_content,
    split_think_tags,
)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ('"plain answer"', ("plain answer", "")),
        ("null", ("", "")),
        ("[]", ("", "")),
        (
            '[{"type":"text","text":"Hello "},{"type":"thinking","thinking":"reason"},'
            '{"type":"text","text":"world"},{"type":"image","url":"ignored"}]',
            ("Hello world", "reason"),
        ),
        (
            '[{"type":"thinking","thinking":[{"type":"text","text":"step "},'
            '{"type":"text","text":"one"}]}]',
            ("", "step one"),
        ),
        ('[{"type":"thinking","thinking":""},{"type":"text"}]', ("", "")),
        ('[{"type":null,"text":null},{"type":"text","text":"ok"}]', ("ok", "")),
        (
            '[{"type":"thinking","thinking":[{"text":null},{"text":"kept"}]}]',
            ("", "kept"),
        ),
    ],
)
def test_decode_message_content_supports_strings_and_typed_parts(raw, want):
    assert decode_message_content(raw) == want


@pytest.mark.parametrize("raw", ["{\"type\":\"text\"}", "42", '"unterminated', '[{"text":42}]'])
def test_decode_message_content_surfaces_invalid_json_or_wire_shapes(raw):
    with pytest.raises(ValueError, match="decode message content"):
        decode_message_content(raw)


def test_split_think_tags_extracts_inline_reasoning_and_preserves_plain_content():
    assert split_think_tags("<think>a</think>b") == ("b", "a")
    assert split_think_tags("  <think> truncated  ") == ("", "truncated")
    assert split_think_tags("plain with spaces ") == ("plain with spaces ", "")


def test_split_think_tags_uses_last_closing_tag_and_trims_tagged_segments():
    assert split_think_tags("<think>first</think>middle</think> answer ") == ("answer", "first</think>middle")
