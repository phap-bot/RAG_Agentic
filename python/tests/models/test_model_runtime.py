import pytest

from rag_agentic.models.api import API
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
from rag_agentic.models.runtime import ModelRef, ModelRuntime, UnsupportedPythonProvider


def test_runtime_resolves_anthropic_model_alias_and_builds_authenticated_client():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="anthropic",
            model="claude-sonnet-4-5-20250929",
            api_key="secret",
            model_id="row-1",
        )
    )

    assert resolved.provider == "anthropic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert resolved.cataloged
    assert resolved.model == "claude-sonnet-4-5-20250929"
    assert resolved.endpoint.model_id == "row-1"
    assert resolved.endpoint.base_url == "https://api.anthropic.com/v1"
    assert resolved.endpoint.auth is not None
    request = resolved.endpoint.new_request(
        resolved.endpoint.resolve("/messages"), {"model": resolved.model}
    )
    assert request.headers["x-api-key"] == "secret"
    assert resolved.settings.default_max_tokens == 4096
    assert resolved.settings.thinking_mode == "budget"
    client = resolved.create_client()
    assert isinstance(client, AnthropicMessagesClient)
    assert client.endpoint is resolved.endpoint


def test_runtime_applies_catalog_compat_and_row_overrides():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="anthropic",
            model="claude-opus-5",
            api_key="secret",
            base_url="https://proxy.example/anthropic",
            extra={"remote_model_name": "wire-opus", "api": "anthropic-messages"},
            custom_headers={"x-tenant": "tenant-1"},
            override={
                "reasoning": True,
                "thinking_levels": {"high": "effort-high"},
                "compat": {"thinking_off_type": "between_tools"},
            },
        )
    )

    assert resolved.cataloged
    assert resolved.model == "wire-opus"
    assert resolved.settings.thinking_mode == "adaptive"
    assert resolved.settings.supports_effort
    assert not resolved.settings.supports_temperature
    assert resolved.settings.thinking_off_type == "between_tools"
    assert resolved.settings.thinking_levels.value("high") == "effort-high"
    assert resolved.endpoint.base_url == "https://proxy.example/anthropic"
    assert resolved.endpoint.headers["x-tenant"] == "tenant-1"


def test_runtime_detects_native_anthropic_by_url_when_provider_is_omitted():
    resolved = ModelRuntime().resolve(
        ModelRef(
            base_url="https://api.anthropic.com/v1",
            model="claude-unknown",
            api_key="secret",
        )
    )
    assert resolved.provider == "anthropic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert not resolved.cataloged
    assert resolved.endpoint.auth is not None


def test_runtime_infers_anthropic_compatibility_suffix_for_generic_proxy():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            base_url="https://relay.example/anthropic",
            model="claude",
            api_key="key",
        )
    )
    assert resolved.provider == "generic"
    assert resolved.protocol == API.ANTHROPIC_MESSAGES
    assert resolved.endpoint.base_url == "https://relay.example/anthropic"
    assert resolved.endpoint.auth is not None


def test_runtime_requires_api_key_for_native_anthropic_provider():
    with pytest.raises(ValueError, match="Anthropic provider: API key is required"):
        ModelRuntime().resolve(
            ModelRef(provider="anthropic", model="claude-sonnet-4-5")
        )


def test_runtime_rejects_unknown_forced_protocol():
    with pytest.raises(ValueError, match="unknown api"):
        ModelRuntime().resolve(
            ModelRef(
                provider="anthropic",
                model="claude-sonnet-4-5",
                api_key="key",
                extra={"api": "no-such-api"},
            )
        )


def test_runtime_keeps_known_unported_vendors_on_go_compatibility_path():
    with pytest.raises(UnsupportedPythonProvider, match="openai"):
        ModelRuntime().resolve(ModelRef(provider="openai", model="gpt-4.1"))
