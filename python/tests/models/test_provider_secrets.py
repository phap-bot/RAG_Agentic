from rag_agentic.models.provider_secrets import (
    DEFAULT_PROVIDER_SECRET_REGISTRY,
    ProviderSecretDefinition,
    ProviderSecretRegistry,
    all_secret_extra_config_keys,
    secret_extra_config_keys,
)


def test_builtin_secret_extra_fields_match_go_provider_metadata():
    assert secret_extra_config_keys(" LKEAP ") == frozenset({"secret_key"})
    assert secret_extra_config_keys("volcengine") == frozenset({"secret_key"})
    assert all_secret_extra_config_keys() == frozenset({"secret_key"})


def test_legacy_provider_is_inferred_from_base_url():
    assert secret_extra_config_keys(
        base_url="https://lkeap.tencentcloudapi.com/rerank"
    ) == frozenset({"secret_key"})
    assert secret_extra_config_keys(
        base_url="https://api-knowledgebase.mlp.cn-beijing.volces.com"
    ) == frozenset({"secret_key"})
    assert secret_extra_config_keys(base_url="https://unknown.example") == frozenset()


def test_registry_replaces_definition_and_resolves_longest_url_match():
    registry = ProviderSecretRegistry(
        [
            ProviderSecretDefinition(
                "short", frozenset({"short_key"}), ("example",), 20
            ),
            ProviderSecretDefinition(
                "specific", frozenset({"specific_key"}), ("api.example",), 30
            ),
        ]
    )
    assert registry.secret_keys(base_url="https://api.example/v1") == frozenset(
        {"specific_key"}
    )

    registry.register(ProviderSecretDefinition("specific", frozenset({"rotated_key"})))
    assert registry.secret_keys("specific") == frozenset({"rotated_key"})


def test_empty_provider_ids_are_rejected():
    try:
        ProviderSecretRegistry([ProviderSecretDefinition("", frozenset())])
    except ValueError as error:
        assert "provider ID" in str(error)
    else:
        raise AssertionError("empty provider ID must be rejected")


def test_builtin_registry_is_shared_and_not_mutated_by_test_registries():
    isolated = ProviderSecretRegistry()
    isolated.register(ProviderSecretDefinition("custom", frozenset({"custom_key"})))
    assert isolated.all_secret_keys() == frozenset({"custom_key"})
    assert DEFAULT_PROVIDER_SECRET_REGISTRY.all_secret_keys() == frozenset(
        {"secret_key"}
    )
