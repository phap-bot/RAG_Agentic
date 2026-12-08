import json

import pytest

from rag_agentic.models.json_field_extractor import JSONFieldExtractor


@pytest.mark.parametrize(
    ("field", "chunks", "expected"),
    [
        ("answer", ['{"answer":"', "Hello", ' world', '"}'], "Hello world"),
        ("answer", ['{"answer":"line1\\nline2', ' and \\"quoted', '\\""}'], 'line1\nline2 and "quoted"'),
        ("answer", ['{"answer":"complete answer here"}'], "complete answer here"),
        ("answer", list('{"answer":"Hi"}'), "Hi"),
        ("answer", ['{"answer":"# Title\\n\\nThis is **bold** and ', '*italic* text.\\n\\n- item 1\\n- item 2"}'], "# Title\n\nThis is **bold** and *italic* text.\n\n- item 1\n- item 2"),
        ("answer", ['{"answer":"Hello \\u4e16\\u754c"}'], "Hello 世界"),
        ("answer", ['{"answer":"before\\', 'nafter"}'], "before\nafter"),
        ("answer", ['{ "answer" : "content here" }'], "content here"),
        ("answer", ['{"answer":""}'], ""),
        ("thought", ['{"thought":"Let me analyze', ' the problem step by step', '","next_thought_needed":true}'], "Let me analyze the problem step by step"),
        ("thought", ['{"thought":"Step 1:\\n- Analyze\\n- Search for \\"relevant\\" info","thought_number":1}'], 'Step 1:\n- Analyze\n- Search for "relevant" info'),
    ],
)
def test_extracts_json_string_incrementally(field, chunks, expected):
    extractor = JSONFieldExtractor(field)
    result = "".join(extractor.feed(chunk) for chunk in chunks)
    assert result == expected
    assert extractor.is_done is True


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        ("content", '{"path":"report.txt","content":"Launch \\ud83d\\ude80\\n"}', "Launch 🚀\n"),
        ("path", '{"path":"\\ud83d\\udcdd.txt","content":"done"}', "📝.txt"),
        ("content", '{"path":"report.txt","content":"\\uD83D\\uDC69\\u200d\\uD83D\\uDD2C"}', "👩‍🔬"),
        ("content", '{"path":"report.txt","content":"\\u4e16\\u754c"}', "世界"),
        ("content", '{"path":"report.txt","content":"Launch 🚀"}', "Launch 🚀"),
        ("content", '{"path":"report.txt","content":"\\ud83d x \\udc00"}', "� x �"),
    ],
)
def test_all_valid_chunk_boundaries_match_json_unicode_decoding(field, raw, expected):
    for split in range(len(raw) + 1):
        extractor = JSONFieldExtractor(field)
        output = extractor.feed(raw[:split]) + extractor.feed(raw[split:])
        assert output == expected, f"split={split}"
        assert extractor.is_done is True, f"split={split}"


def test_holds_high_surrogate_until_matching_low_surrogate_arrives():
    extractor = JSONFieldExtractor("content")
    assert extractor.feed('{"path":"report.txt","content":"Launch \\ud83d') == "Launch "
    assert extractor.feed("\\ud") == ""
    assert extractor.feed('e80"}') == "🚀"
    assert extractor.is_done is True


@pytest.mark.parametrize(
    ("field", "raw", "expected"),
    [
        ("content", '{"path":"content","content":"real file contents\\n"}', "real file contents\n"),
        ("path", '{"content":"path","path":"notes/report.txt"}', "notes/report.txt"),
        ("content", '{"path":"normal.txt","content":"ordinary text"}', "ordinary text"),
    ],
)
def test_ignores_same_named_values_until_a_key_colon_pair_is_found(field, raw, expected):
    extractor = JSONFieldExtractor(field)
    assert extractor.feed(raw) == expected


def test_returns_empty_before_field_and_ignores_all_input_after_completion():
    extractor = JSONFieldExtractor("thought")
    assert extractor.feed('{"other":"value"') == ""
    assert extractor.feed(',"thought":"found"}') == "found"
    assert extractor.feed(',"thought":"ignored"') == ""
    assert extractor.is_done is True

