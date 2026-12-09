import pytest

from rag_agentic.models.api import API, Options
from rag_agentic.models.protocols.anthropic_messages_client import (
    AnthropicMessagesClient,
)
from rag_agentic.models.protocols.openai_responses_client import OpenAIResponsesClient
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
    with pytest.raises(UnsupportedPythonProvider, match="gemini"):
        ModelRuntime().resolve(
            ModelRef(
                provider="gemini",
                model="gemini-2.5-flash",
                base_url="https://generativelanguage.googleapis.com/v1beta",
            )
        )


def test_runtime_resolves_openai_completions_settings_from_vendor_and_catalog():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert resolved.cataloged
    assert resolved.reasoning
    assert not resolved.request_settings.supports_temperature
    assert resolved.request_settings.max_tokens_field == "max_completion_tokens"
    assert resolved.request_settings.supports_store
    assert resolved.request_settings.prompt_cache_key
    assert resolved.response_settings.prompt_cache_accounting
    assert resolved.thinking_settings.format == "openai"
    assert resolved.thinking_settings.supports_reasoning_effort
    assert resolved.message_settings.supports_developer_role
    assert resolved.thinking_levels.value("minimal") == "low"
    assert resolved.endpoint.auth is not None

    client = resolved.create_client()
    body = client.build_request_body([], None, stream=False)
    assert body["model"] == "gpt-5.6"
    assert body["store"] is False


def test_runtime_uses_generic_provider_openai_compatible_defaults():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="generic",
            model="self-hosted-model",
            base_url="http://localhost:8000/v1",
        )
    )

    assert resolved.protocol == API.OPENAI_COMPLETIONS
    assert not resolved.cataloged
    assert resolved.request_settings.max_tokens_field == "max_tokens"
    assert resolved.thinking_settings.format == "chat-template-kwargs"
    assert not resolved.thinking_settings.supports_reasoning_effort
    assert resolved.endpoint.auth is None


def test_runtime_selects_openai_responses_for_first_party_host():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://api.openai.com/v1/",
            api_key="secret",
        )
    )

    assert resolved.protocol == API.OPENAI_RESPONSES
    client = resolved.create_client()
    assert isinstance(client, OpenAIResponsesClient)
    assert client.settings.supports_encrypted_reasoning
    assert client.settings.supports_reasoning_summary


def test_runtime_applies_openai_responses_row_compat_overlay():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://api.openai.com/v1",
            api_key="secret",
            override={
                "compat": {
                    "supports_reasoning_summary": False,
                    "extra_body": {"service_tier": "priority"},
                }
            },
        )
    )

    assert resolved.protocol == API.OPENAI_RESPONSES
    assert not resolved.responses_settings.supports_reasoning_summary
    assert resolved.responses_settings.extra_body["service_tier"] == "priority"


def test_openai_client_uses_resolved_model_thinking_level_mapping():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    body = resolved.create_client().build_request_body(
        [], Options(reasoning_effort="minimal"), stream=False
    )
    assert body["reasoning_effort"] == "low"


def test_openai_runtime_resolution_preserves_empty_bearer_credential_behavior():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-4.1",
            base_url="https://openai-relay.example/v1",
        )
    )

    assert resolved.endpoint.auth is None


def test_openai_compat_null_values_leave_defaults_unchanged():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
            override={"compat": {"supports_temperature": None, "extra_body": None}},
        )
    )

    assert resolved.request_settings.supports_temperature is False
    assert resolved.request_settings.extra_body is None


def test_openai_row_compat_overrides_catalog_and_reaches_request_body():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-5.6",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
            override={
                "compat": {
                    "supports_temperature": True,
                    "extra_body": {"service_tier": "flex"},
                }
            },
        )
    )

    body = resolved.create_client().build_request_body(
        [],
        Options(temperature=0.2, max_tokens=88, reasoning_effort="minimal"),
        stream=False,
    )
    assert body["temperature"] == 0.2
    assert body["max_completion_tokens"] == 88
    assert body["reasoning_effort"] == "low"
    assert body["service_tier"] == "flex"


def test_non_reasoning_openai_catalog_model_suppresses_thinking_controls():
    resolved = ModelRuntime().resolve(
        ModelRef(
            provider="openai",
            model="gpt-4.1",
            base_url="https://openai-relay.example/v1",
            api_key="secret",
        )
    )

    assert not resolved.reasoning
    assert resolved.thinking_settings.format == "none"
    assert resolved.thinking_levels.supported_levels() == []
