import pytest

from rag_agentic.models.model_debug import (
    ModelDebugOptionsError,
    parse_model_debug_options,
    redact_debug_config,
)
from rag_agentic.models.provider_secrets import (
    ProviderSecretDefinition,
    ProviderSecretRegistry,
)


def test_parse_preserves_explicit_false_zero_and_limits():
    options = parse_model_debug_options(
        '{"thinking":false,"temperature":0,"top_p":1,"max_tokens":256}'
    )

    assert options.thinking is False
    assert options.temperature == 0.0
    assert options.top_p == 1.0
    assert options.max_tokens == 256


def test_parse_defaults_and_null_pointer_fields():
    assert parse_model_debug_options("  \n ") == parse_model_debug_options("{}")
    options = parse_model_debug_options(
        '{"temperature":null,"top_p":null,"max_tokens":null,"thinking":null}'
    )
    assert options.temperature is None
    assert options.top_p is None
    assert options.max_tokens is None
    assert options.thinking is None


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ('{"max_tokens":0}', "max_tokens must be between 1 and 8192"),
        ('{"max_tokens":8193}', "max_tokens must be between 1 and 8192"),
        ('{"temperature":-0.01}', "temperature must be between 0 and 2"),
        ('{"temperature":2.01}', "temperature must be between 0 and 2"),
        ('{"top_p":0}', "top_p must be greater than 0 and at most 1"),
        ('{"top_p":1.01}', "top_p must be greater than 0 and at most 1"),
        ('{"reasoning_effort":"ultra"}', "reasoning_effort must be one of"),
    ],
)
def test_parse_rejects_values_outside_go_limits(raw, message):
    with pytest.raises(ModelDebugOptionsError, match=message):
        parse_model_debug_options(raw)


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '"options"',
        '{"thinking":0}',
        '{"similarity":"false"}',
        '{"temperature":"0"}',
        '{"temperature":1e10000}',
        '{"max_tokens":1.0}',
        '{"max_tokens":9223372036854775808}',
        '{"temperature":NaN}',
        "{",
    ],
)
def test_parse_rejects_wrong_json_shapes_and_types(raw):
    with pytest.raises(ModelDebugOptionsError):
        parse_model_debug_options(raw)


def test_parse_uses_go_case_insensitive_field_matching_and_ignores_unknowns():
    options = parse_model_debug_options(
        '{"Thinking":false,"SIMILARITY":true,"future_option":42}'
    )

    assert options.thinking is False
    assert options.similarity is True


def test_redact_debug_config_masks_declared_and_heuristic_secrets():
    registry = ProviderSecretRegistry(
        [ProviderSecretDefinition("example", frozenset({"signing_material"}))]
    )

    assert redact_debug_config(
        {
            "thinking_control": "enable_thinking",
            "signing_material": "private",
            "access_token": "private-too",
        },
        registry=registry,
    ) == {
        "thinking_control": "enable_thinking",
        "signing_material": "[REDACTED]",
        "access_token": "[REDACTED]",
    }
    assert redact_debug_config({}) is None
