import pytest

from rag_agentic.application.system_setting_registry import (
    SYSTEM_SETTING_REGISTRY,
    encode_setting_value,
    validate_setting_update,
)


def test_system_setting_registry_contains_go_setting_keys_and_metadata():
    assert len(SYSTEM_SETTING_REGISTRY) == 19
    assert SYSTEM_SETTING_REGISTRY["model.max_concurrency"].default == 32
    assert SYSTEM_SETTING_REGISTRY["auth.registration_mode"].enum == (
        "self_serve",
        "invite_register",
        "invite_only",
    )
    assert SYSTEM_SETTING_REGISTRY["asynq.wiki_concurrency"].requires_restart


@pytest.mark.parametrize(
    ("key", "raw", "expected"),
    [
        ("auth.registration_mode", "invite_only", "invite_only"),
        ("tenant.self_service_creation_enabled", True, True),
        ("tenant.max_owned_per_user", "-2", -2),
        ("model.max_concurrency", 3.0, 3),
        ("ssrf.whitelist", [" example.com ", "*.foo.example", "10.0.0.1/8"], [
            "example.com",
            "*.foo.example",
            "10.0.0.1/8",
        ]),
        ("ssrf.whitelist", "example.com, , *.foo.example", [
            "example.com",
            "*.foo.example",
        ]),
    ],
)
def test_registry_validates_supported_updates(key, raw, expected):
    assert validate_setting_update(key, raw) == expected


@pytest.mark.parametrize(
    ("key", "raw", "error"),
    [
        ("unknown.key", True, "unknown setting key"),
        ("auth.registration_mode", "open", "not in"),
        ("asynq.core_concurrency", 0, "at least 1"),
        ("asynq.core_concurrency", "2", "expected integer"),
        ("asynq.wiki_concurrency", -1, "at least 1"),
        ("model.max_concurrency", True, "expected integer"),
        ("model.max_concurrency", 1.25, "expected integer"),
        ("tenant.self_service_creation_enabled", "true", "expected bool"),
        ("ssrf.whitelist", ["10.1.2.3/99"], "invalid CIDR"),
        ("ssrf.whitelist", ["bad.*.example"], "not supported"),
    ],
)
def test_registry_rejects_invalid_updates(key, raw, error):
    with pytest.raises(ValueError, match=error):
        validate_setting_update(key, raw)


@pytest.mark.parametrize(
    ("value_type", "raw", "expected"),
    [
        ("int", 1 << 63, None),
        ("string", 1, None),
        ("bool", 1, None),
        ("string_list", ["a", 1], None),
        ("string_list", " a, , b ", ["a", "b"]),
        ("string_list", [], []),
    ],
)
def test_encode_setting_value_enforces_type_contract(value_type, raw, expected):
    if expected is None:
        with pytest.raises(ValueError):
            encode_setting_value(value_type, raw)
    else:
        assert encode_setting_value(value_type, raw) == expected
