import base64

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.models.runtime import ModelRuntime
from rag_agentic.transport.model_catalog import (
    ModelCatalogPrincipal,
    create_model_catalog_router,
)


def _client(principal=None, runtime=None):
    app = FastAPI()
    app.include_router(
        create_model_catalog_router(
            principal_dependency=lambda: principal or ModelCatalogPrincipal(),
            runtime=runtime or ModelRuntime(),
        ),
        prefix="/api/v1",
    )
    return TestClient(app)


def test_provider_list_filters_types_and_hides_default_urls_from_viewers():
    client = _client()
    response = client.get("/api/v1/models/providers?model_type=rerank")
    assert response.status_code == 200
    providers = response.json()["data"]
    assert providers
    assert all("rerank" in provider["modelTypes"] for provider in providers)
    assert all(provider["defaultUrls"] is None for provider in providers)
    assert all(
        provider["icon"].startswith("data:image/svg+xml;base64,")
        for provider in providers
    )
    for provider in providers:
        icon = provider["icon"].split(",", 1)[1]
        assert base64.b64decode(icon).lstrip().startswith(b"<svg")
    cohere = next(provider for provider in providers if provider["value"] == "cohere")
    assert cohere["models"]

    bad_type = client.get("/api/v1/models/providers?model_type=unknown")
    assert bad_type.status_code == 400
    assert bad_type.json()["error"]["message"] == "unknown model_type"


def test_provider_details_keep_metadata_catalog_and_privileged_urls():
    client = _client(ModelCatalogPrincipal(can_view_integration_secrets=True))
    response = client.get("/api/v1/models/providers/lkeap?model_type=rerank")
    assert response.status_code == 200
    provider = response.json()["data"]
    assert provider["defaultUrls"]["chat"].startswith("https://")
    assert provider["credentialLabels"][0]["label"] == "SecretId"
    assert provider["extraFields"][0]["secret"] is True
    assert provider["models"]
    assert all(model["type"] == "rerank" for model in provider["models"])

    missing = client.get("/api/v1/models/providers/not-registered")
    assert missing.status_code == 404
    unsupported = client.get("/api/v1/models/providers/anthropic?model_type=embedding")
    assert unsupported.status_code == 400
    assert unsupported.json()["error"]["message"] == (
        "provider does not offer this model_type"
    )


def test_provider_overlay_default_urls_remain_admin_only():
    runtime = ModelRuntime()
    runtime.apply_overlay(
        {
            "providers": {
                "azure_openai": {
                    "base_urls": {"KnowledgeQA": "https://internal.example/openai/v1"}
                }
            }
        }
    )
    admin = _client(ModelCatalogPrincipal(can_view_integration_secrets=True), runtime)
    viewer = _client(runtime=runtime)

    admin_data = admin.get("/api/v1/models/providers/azure_openai").json()["data"]
    viewer_data = viewer.get("/api/v1/models/providers/azure_openai").json()["data"]
    assert admin_data["defaultUrls"]["chat"] == "https://internal.example/openai/v1"
    assert viewer_data["defaultUrls"] is None

    resolved = admin.get(
        "/api/v1/models/catalog/resolve",
        params={"provider": "azure_openai", "model": "gpt-4o"},
    ).json()["data"]
    assert resolved["base_url"] == "https://internal.example/openai/v1"
    assert resolved["url"] == "https://internal.example/openai/v1/chat/completions"


def test_provider_keyword_filters_model_id_and_display_name():
    client = _client()
    response = client.get(
        "/api/v1/models/providers/openai?model_type=chat&keyword=gpt-4o"
    )
    assert response.status_code == 200
    models = response.json()["data"]["models"]
    assert models
    assert all(
        "gpt-4o" in item["id"].casefold() or "gpt-4o" in item["name"].casefold()
        for item in models
    )


def test_resolve_get_forwards_provider_fields_and_hides_endpoint_from_viewers():
    query = {
        "provider": "azure_openai",
        "model": "gpt-4o",
        "base_url": "https://acme.openai.azure.com",
        "model_type": "chat",
        "api_version": "2025-04-01-preview",
    }
    admin = _client(ModelCatalogPrincipal(can_view_integration_secrets=True))
    visible = admin.get("/api/v1/models/catalog/resolve", params=query)
    assert visible.status_code == 200
    data = visible.json()["data"]
    assert data["provider"] == "azure_openai"
    assert data["cataloged"] is True
    assert data["base_url"] == "https://acme.openai.azure.com"
    assert "/openai/deployments/" in data["url"]
    assert "api-version=2025-04-01-preview" in data["url"]

    viewer = _client()
    hidden = viewer.get("/api/v1/models/catalog/resolve", params=query)
    assert hidden.status_code == 200
    hidden_data = hidden.json()["data"]
    assert "base_url" not in hidden_data and "url" not in hidden_data
    assert hidden_data["api"] and hidden_data["capabilities"]["cataloged"] is True


def test_resolve_post_applies_draft_spec_and_remote_model_name():
    client = _client(ModelCatalogPrincipal(can_view_integration_secrets=True))
    response = client.post(
        "/api/v1/models/catalog/resolve",
        json={
            "provider": "openai",
            "model": "gpt-4o",
            "model_type": "chat",
            "remote_model_name": "deployment-alias",
            "spec": {
                "api": "openai-responses",
                "reasoning": False,
                "input": ["text"],
                "context_window": 65536,
                "max_output_tokens": 8192,
            },
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["remote_model"] == "deployment-alias"
    assert data["api"] == "openai-responses"
    assert data["model"]["api"] == "openai-responses"
    assert data["capabilities"]["reasoning"] is False
    assert data["capabilities"]["context_window"] == 65536
    assert data["capabilities"]["max_output_tokens"] == 8192


def test_resolve_ignores_secret_query_fields_and_defaults_unknown_type_to_chat():
    client = _client()
    response = client.get(
        "/api/v1/models/catalog/resolve",
        params={
            "provider": "openai",
            "model": "gpt-4o",
            "model_type": "invalid",
            "api_key": "must-not-appear",
        },
    )
    assert response.status_code == 200
    data = response.json()["data"]
    assert data["cataloged"] is True
    assert "must-not-appear" not in response.text


def test_resolve_handles_embedding_rerank_and_transcription_model_types():
    client = _client()
    cases = (
        ("openai", "text-embedding-3-small", "embedding"),
        ("cohere", "rerank-v4.0-pro", "rerank"),
        ("openai", "whisper-1", "asr"),
    )
    for provider, model, model_type in cases:
        response = client.get(
            "/api/v1/models/catalog/resolve",
            params={"provider": provider, "model": model, "model_type": model_type},
        )
        assert response.status_code == 200, response.text
        data = response.json()["data"]
        assert data["provider"] == provider
        assert data["cataloged"] is True
        assert data["model"]["id"] == model
        assert data["capabilities"]["provider"] == provider


def test_resolve_post_rejects_invalid_json_shapes_and_spec_types():
    client = _client()
    bad_field = client.post("/api/v1/models/catalog/resolve", json={"provider": 7})
    assert bad_field.status_code == 400
    assert "invalid resolve field: provider" in bad_field.json()["error"]["message"]

    bad_spec = client.post(
        "/api/v1/models/catalog/resolve",
        json={"provider": "openai", "spec": {"reasoning": "yes"}},
    )
    assert bad_spec.status_code == 400
    assert bad_spec.json()["error"]["message"] == "invalid model spec"

    malformed = client.post(
        "/api/v1/models/catalog/resolve",
        content="{broken",
        headers={"content-type": "application/json"},
    )
    assert malformed.status_code == 400
