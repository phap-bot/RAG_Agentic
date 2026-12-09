import pytest

from rag_agentic.models.protocols.ollama_embedding import OllamaEmbedder
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.embedding_runtime import (
    EmbeddingConfig,
    UnsupportedPythonEmbeddingSource,
    config_from_model,
    create_local_ollama_embedder,
)
from rag_agentic.models.embedding_concurrency import ConcurrencyEmbedder


def test_config_from_model_maps_go_model_fields_and_cloud_credentials():
    config = config_from_model(
        {
            "id": "embed-1",
            "name": "bge-m3",
            "source": "local",
            "parameters": {
                "base_url": "http://ollama:11434",
                "api_key": "ignored-for-local",
                "provider": "ollama",
                "embedding_parameters": {
                    "dimension": 1024,
                    "truncate_prompt_tokens": 512,
                    "supports_dimension_override": True,
                },
                "max_concurrency": 3,
                "extra_config": {"keep_alive": "30m"},
                "custom_headers": {"X-Trace": "trace-1"},
                "spec": {"api": "ollama-embed"},
            },
        },
        app_id="cloud-app",
        app_secret="cloud-secret",
    )

    assert config == EmbeddingConfig(
        source="local",
        base_url="http://ollama:11434",
        model_name="bge-m3",
        api_key="ignored-for-local",
        truncate_prompt_tokens=512,
        dimensions=1024,
        supports_dimension_override=True,
        model_id="embed-1",
        provider="ollama",
        max_concurrency=3,
        spec={"api": "ollama-embed"},
        extra_config={"keep_alive": "30m"},
        custom_headers={"X-Trace": "trace-1"},
        app_id="cloud-app",
        app_secret="cloud-secret",
    )
    assert "ignored-for-local" not in repr(config)
    assert "cloud-secret" not in repr(config)
    assert "X-Trace" not in repr(config)


def test_config_from_none_matches_zero_value_go_config():
    assert config_from_model(None) == EmbeddingConfig()


@pytest.mark.parametrize(
    ("model", "message"),
    [
        ({"source": 7}, "model.source must be a string"),
        (
            {"parameters": {"embedding_parameters": {"dimension": "1024"}}},
            "embedding_parameters.dimension must be an integer",
        ),
        (
            {"parameters": {"extra_config": {"keep_alive": 30}}},
            "model parameters extra_config must contain string values",
        ),
    ],
)
def test_config_from_model_rejects_invalid_go_typed_fields(model, message):
    with pytest.raises(ValueError, match=message):
        config_from_model(model)


def test_local_factory_builds_ollama_embedder_from_model_config():
    config = EmbeddingConfig(
        source="LOCAL",
        model_name="bge-m3",
        truncate_prompt_tokens=512,
        dimensions=1024,
        supports_dimension_override=True,
        model_id="embed-2",
        max_concurrency=3,
        extra_config={"keep_alive": "1h"},
    )
    service = OllamaService(base_url="http://localhost:11434", optional=True)

    embedder = create_local_ollama_embedder(config, service=service)

    assert isinstance(embedder, ConcurrencyEmbedder)
    assert isinstance(embedder.inner, OllamaEmbedder)
    assert embedder.service is service
    assert embedder.get_model_name() == "bge-m3"
    assert embedder.get_model_id() == "embed-2"
    assert embedder.get_dimensions() == 1024
    assert embedder.max_concurrency == 3
    request = embedder.build_embedding_request(["text"])
    assert request["dimensions"] == 1024
    assert request["options"] == {"num_ctx": 512}
    assert request["keep_alive"] == "1h0m0s"


def test_local_factory_preserves_ollama_zero_value_defaults():
    embedder = create_local_ollama_embedder(
        EmbeddingConfig(source="local"),
        service=OllamaService(base_url="http://localhost:11434", optional=True),
    )

    request = embedder.build_embedding_request(["text"])
    assert request["model"] == "nomic-embed-text"
    assert request["options"] == {"num_ctx": 511}


def test_remote_source_uses_go_compatibility_path_until_migrated():
    with pytest.raises(
        UnsupportedPythonEmbeddingSource,
        match="keep this source on the Go compatibility path",
    ):
        create_local_ollama_embedder(
            EmbeddingConfig(source="remote"),
            service=OllamaService(base_url="http://localhost:11434", optional=True),
        )


def test_unknown_source_matches_go_factory_error():
    with pytest.raises(ValueError, match="unsupported embedder source: custom"):
        create_local_ollama_embedder(
            EmbeddingConfig(source="custom"),
            service=OllamaService(base_url="http://localhost:11434", optional=True),
        )
