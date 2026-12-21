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
