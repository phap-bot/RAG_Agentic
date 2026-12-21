from rag_agentic.application.json_repair import repair_unescaped_value_quotes


def test_repair_escapes_stray_quotes_only_inside_object_string_values():
    malformed = '{"summary":"包含"quoted" words"}'

    assert repair_unescaped_value_quotes(malformed) == (
        '{"summary":"包含\\"quoted\\" words"}'
    )


def test_repair_leaves_valid_json_and_ambiguous_keys_or_array_values_unchanged():
    valid = '{"summary":"already \\"quoted\\""}'
    malformed_key = '{"bad"key":"value"}'
    malformed_array_value = '["bad"value"]'

    assert repair_unescaped_value_quotes(valid) == valid
    assert repair_unescaped_value_quotes(malformed_key) == malformed_key
    assert repair_unescaped_value_quotes(malformed_array_value) == malformed_array_value
