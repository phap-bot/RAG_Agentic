import json

import pytest

from rag_agentic.application.json_document_parser import (
    DEFAULT_JSON_CHUNK_SIZE,
    EmptyJSONContentError,
    InvalidJSONContentError,
    json_to_markdown,
    validate_json_content,
)


def _blocks(markdown):
    return [
        block.removeprefix("```json\n").removesuffix("\n```")
        for block in markdown.split("\n\n")
    ]


def test_json_small_values_are_valid_fenced_markdown_and_arrays_use_index_objects():
    validate_json_content(
        ('\ufeff{"name":"café","value":123456789012345678901234567890}').encode("utf-8")
    )
    result = json_to_markdown(b"\xef\xbb\xbf[{\"id\":1},{\"id\":2}]")

    assert result.startswith("```json\n")
    assert json.loads(_blocks(result)[0]) == {"0": {"id": 1}, "1": {"id": 2}}
    assert json_to_markdown('{"html":"<tag>&value"}') == (
        '```json\n{\n  "html": "<tag>&value"\n}\n```'
    )


@pytest.mark.parametrize("content", [b"", b" \n", "\ufeff\t"])
def test_empty_json_raises_specific_error(content):
    with pytest.raises(EmptyJSONContentError, match="empty JSON content"):
        validate_json_content(content)


@pytest.mark.parametrize(
    "content",
    [b"{broken", b"{} trailing", b"NaN", b"Infinity", b"\xff"],
)
def test_invalid_json_is_rejected_without_coercion(content):
    with pytest.raises(InvalidJSONContentError, match="invalid JSON content"):
        json_to_markdown(content)


def test_large_json_splits_into_valid_blocks_and_preserves_full_object_paths():
    source = {
        "config": {
            "database": {
                f"field_{index:02d}": f"value-{index}-" + "x" * 90
                for index in range(45)
            }
        }
    }

    blocks = _blocks(json_to_markdown(json.dumps(source, separators=(",", ":"))))

    assert len(blocks) > 1
    seen = set()
    for block in blocks:
        decoded = json.loads(block)
        assert list(decoded) == ["config"]
        assert list(decoded["config"]) == ["database"]
        for key, value in decoded["config"]["database"].items():
            assert source["config"]["database"][key] == value
            assert key not in seen
            seen.add(key)
    assert seen == set(source["config"]["database"])


def test_large_json_numbers_keep_their_original_decimal_spelling():
    value = '9007199254740993.2500'
    result = json_to_markdown('{"amount":' + value + '}')
    assert '"amount": 9007199254740993.2500' in result


def test_invalid_unicode_is_replaced_like_go_encoding_json():
    invalid_utf8 = b'{"text":"\xff"}'
    escaped_surrogate = '{"text":"\\ud800"}'

    assert json.loads(_blocks(json_to_markdown(invalid_utf8))[0]) == {"text": "\ufffd"}
    assert json.loads(_blocks(json_to_markdown(escaped_surrogate))[0]) == {"text": "\ufffd"}


def test_an_indivisible_value_larger_than_target_remains_valid_in_one_block():
    source = {"payload": "x" * (DEFAULT_JSON_CHUNK_SIZE * 2)}
    blocks = _blocks(json_to_markdown(json.dumps(source)))
    assert len(blocks) == 1
    assert json.loads(blocks[0]) == source


def test_numeric_array_keys_sort_by_integer_then_original_key():
    source = {"items": {key: "x" * (DEFAULT_JSON_CHUNK_SIZE * 2) for key in ("01", "1", "2", "10")}}
    blocks = _blocks(json_to_markdown(json.dumps(source, separators=(",", ":"))))

    assert len(blocks) == 4
    assert [next(iter(json.loads(block)["items"])) for block in blocks] == ["01", "1", "2", "10"]
