from threading import Event

import pytest

from rag_agentic.application.audio_transcription import transcribe_audio_for_knowledge
from rag_agentic.application.model_service import (
    InvalidRerankModelError,
    ModelNotFoundError,
    ModelService,
    RERANK_MODEL_SOURCE_AUTO,
    RERANK_MODEL_SOURCE_REQUEST,
    RERANK_MODEL_SOURCE_TENANT,
)
from rag_agentic.models.transcription_contracts import (
    TranscriptionResult,
    TranscriptionSegment,
)


class ModelRepository:
    def __init__(self, model=None, error=None, models=None, list_error=None):
        self.model = model
        self.error = error
        self.models = models or []
        self.list_error = list_error
        self.calls = []
        self.list_calls = []

    def get_by_id(self, tenant_id, model_id):
        self.calls.append((tenant_id, model_id))
        if self.error:
            raise self.error
        return self.model

    def list_for_tenant(self, tenant_id):
        self.list_calls.append(tenant_id)
        if self.list_error:
            raise self.list_error
        return self.models


def test_resolve_rerank_model_prefers_valid_request_and_checks_tenant_row():
    repository = ModelRepository(
        {"id": "rerank-row", "type": "Rerank", "status": "active"}
    )
    service = ModelService(repository)

    selection = service.resolve_rerank_model(42, "rerank-row", "pinned-rerank")

    assert (selection.model_id, selection.source) == (
        "rerank-row",
        RERANK_MODEL_SOURCE_REQUEST,
    )
    assert repository.calls == [(42, "rerank-row")]
    assert repository.list_calls == []


@pytest.mark.parametrize(
    "row, requested, message",
    [
        (None, "missing", "not found or not active"),
        ({"id": "inactive", "type": "Rerank", "status": "downloading"}, "inactive", "not found or not active"),
        ({"id": "chat", "type": "KnowledgeQA", "status": "active"}, "chat", "KnowledgeQA model, not a rerank model"),
    ],
)
def test_resolve_rerank_model_rejects_invalid_explicit_model(row, requested, message):
    service = ModelService(ModelRepository(row))

    with pytest.raises(InvalidRerankModelError, match=message):
        service.resolve_rerank_model(42, requested, "pinned-rerank")


def test_resolve_rerank_model_returns_tenant_pin_without_repository_lookup():
    repository = ModelRepository()
    selection = ModelService(repository).resolve_rerank_model(
        42, configured_model_id="stale-legacy-pin"
    )

    assert (selection.model_id, selection.source) == (
        "stale-legacy-pin",
        RERANK_MODEL_SOURCE_TENANT,
    )
    assert repository.calls == []
    assert repository.list_calls == []


def test_resolve_rerank_model_uses_go_default_priority_and_skips_unusable_models():
    repository = ModelRepository(
        models=[
            {"id": "wrong-type", "type": "KnowledgeQA", "status": "active", "default_for": ["Rerank"]},
            {"id": "inactive", "type": "Rerank", "status": "downloading", "is_default": True},
            {"id": "first", "type": "Rerank", "status": "active"},
            {"id": "deployment", "type": "Rerank", "status": "active", "is_default": True},
            {"id": "workspace", "type": "Rerank", "status": "active", "default_for": ["Rerank"]},
        ]
    )
    service = ModelService(repository)

    selection = service.resolve_rerank_model(42)

    assert (selection.model_id, selection.source) == (
        "workspace",
        RERANK_MODEL_SOURCE_AUTO,
    )
    assert repository.list_calls == [42]


def test_resolve_rerank_model_falls_back_to_deployment_default_then_first_active():
    models = [
        {"id": "first", "type": "Rerank", "status": "active"},
        {"id": "deployment", "type": "Rerank", "status": "active", "is_default": True},
    ]
    repository = ModelRepository(models=models)
    assert ModelService(repository).resolve_rerank_model(42).model_id == "deployment"

    repository.models = models[:1]
    assert ModelService(repository).resolve_rerank_model(42).model_id == "first"


def test_resolve_rerank_model_auto_detection_failure_is_best_effort(caplog):
    repository = ModelRepository(list_error=RuntimeError("database unavailable"))
    selection = ModelService(repository).resolve_rerank_model(42)

    assert (selection.model_id, selection.source) == ("", "")
    assert "failed to auto-detect rerank model" in caplog.text


class FakeTranscriber:
    def __init__(self, result):
        self.result = result
        self.call = None

    def transcribe(self, audio, file_name, *, cancellation_event=None):
        from rag_agentic.models.transcription_runtime import _language

        self.call = (audio, file_name, _language(), cancellation_event)
        return self.result


def test_get_asr_model_is_tenant_scoped_and_wires_model_row_into_ingestion():
    row = {
        "id": "asr-row",
        "name": "whisper-1",
        "source": "remote",
        "type": "ASR",
        "status": "active",
        "parameters": {
            "base_url": "https://asr.example.test/v1",
            "api_key": "secret",
            "provider": "openai",
            "extra_config": {"remote_model_name": "whisper-deployment"},
            "custom_headers": {"X-Tenant": "workspace"},
        },
    }
    repository = ModelRepository(row)
    built = []
    transcriber = FakeTranscriber(
        TranscriptionResult(
            text="hello world",
            segments=[TranscriptionSegment(0.25, 1.5, " hello world ")],
        )
    )

    def factory(config):
        built.append(config)
        return transcriber

    service = ModelService(repository, transcriber_factory=factory)
    asr = service.get_asr_model(42, "asr-row")
    text, blocks = transcribe_audio_for_knowledge(
        asr, b"audio", "meeting.wav", language="zh"
    )

    assert repository.calls == [(42, "asr-row")]
    assert built[0].model_id == "asr-row"
    assert built[0].model_name == "whisper-1"
    assert built[0].extra_config == {"remote_model_name": "whisper-deployment"}
    assert built[0].custom_headers == {"X-Tenant": "workspace"}
    assert text == "hello world"
    assert [(block.start, block.end) for block in blocks] == [(0, 11)]
    assert blocks[0].locator.start_ms == 250
    assert blocks[0].locator.end_ms == 1500
    assert transcriber.call[:3] == (b"audio", "meeting.wav", "zh")


def test_get_asr_model_rejects_empty_id_without_repository_access():
    repository = ModelRepository({"id": "unexpected"})
    service = ModelService(repository, transcriber_factory=lambda _config: object())

    with pytest.raises(ValueError, match="model ID cannot be empty"):
        service.get_asr_model(42, "")

    assert repository.calls == []


def test_get_asr_model_returns_not_found_for_missing_tenant_model():
    repository = ModelRepository()
    service = ModelService(repository, transcriber_factory=lambda _config: object())

    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.get_asr_model(42, "missing")


def test_get_asr_model_propagates_repository_failure():
    failure = RuntimeError("database unavailable")
    repository = ModelRepository(error=failure)
    service = ModelService(repository, transcriber_factory=lambda _config: object())

    with pytest.raises(RuntimeError, match="database unavailable") as caught:
        service.get_asr_model(42, "asr-row")

    assert caught.value is failure


def test_get_asr_model_preserves_go_behavior_without_type_or_status_gate():
    repository = ModelRepository(
        {
            "id": "legacy-row",
            "name": "whisper-1",
            "type": "chat",
            "status": "inactive",
            "parameters": {"base_url": "https://asr.example.test/v1"},
        }
    )
    built = []
    service = ModelService(
        repository,
        transcriber_factory=lambda config: built.append(config) or object(),
    )

    assert service.get_asr_model(42, "legacy-row") is not None
    assert built[0].model_id == "legacy-row"


def test_get_vlm_model_maps_tenant_scoped_row_to_vlm_factory():
    row = {
        "id": "vision-row",
        "name": "vision-model",
        "source": "remote",
        "type": "VLLM",
        "parameters": {
            "base_url": "https://vision.example.test/v1",
            "api_key": "secret",
            "provider": "openai",
            "interface_type": "openai",
            "max_concurrency": 3,
            "extra_config": {"temperature": "0.2"},
            "custom_headers": {"X-Tenant": "workspace"},
            "spec": {"protocol": "responses"},
        },
    }
    repository = ModelRepository(row)
    configs = []
    model = object()
    service = ModelService(
        repository,
        vlm_factory=lambda config: configs.append(config) or model,
    )

    assert service.get_vlm_model(42, "vision-row") is model
    assert repository.calls == [(42, "vision-row")]
    assert configs[0].model_id == "vision-row"
    assert configs[0].model_name == "vision-model"
    assert configs[0].base_url == "https://vision.example.test/v1"
    assert configs[0].extra == {"temperature": "0.2"}
    assert configs[0].custom_headers == {"X-Tenant": "workspace"}
    assert configs[0].override == {"protocol": "responses"}
    assert configs[0].max_concurrency == 3


def test_model_service_adapts_vlm_to_agent_tool_image_description():
    row = {
        "id": "vision-row",
        "name": "vision-model",
        "source": "remote",
        "parameters": {"base_url": "https://vision.example.test/v1"},
    }
    calls = []

    class FakeVLM:
        def predict(self, images, prompt, options=None, *, cancellation_event=None):
            calls.append((images, prompt, options, cancellation_event))
            return "chart summary"

    service = ModelService(ModelRepository(row), vlm_factory=lambda _config: FakeVLM())
    describe = service.get_tool_image_describer(7, "vision-row")
    cancelled = Event()

    assert describe(b"image-bytes", "Read this chart", cancellation_event=cancelled) == "chart summary"
    assert calls == [([b"image-bytes"], "Read this chart", None, cancelled)]


def test_get_vlm_model_defaults_local_interface_to_ollama():
    repository = ModelRepository(
        {"id": "local", "name": "llava", "source": "local", "parameters": {}}
    )
    configs = []
    service = ModelService(
        repository,
        vlm_factory=lambda config: configs.append(config) or object(),
    )

    service.get_vlm_model(9, "local")

    assert configs[0].interface_type == "ollama"


def test_get_vlm_model_resolves_missing_tenant_cloud_credentials():
    repository = ModelRepository(
        {
            "id": "cloud",
            "name": "cloud-vision",
            "source": "remote",
            "parameters": {"provider": "weknoracloud"},
        }
    )
    configs = []
    resolved = []
    service = ModelService(
        repository,
        vlm_factory=lambda config: configs.append(config) or object(),
        vlm_cloud_credentials_resolver=lambda tenant, parameters: (
            resolved.append((tenant, parameters)) or ("app", "secret")
        ),
    )

    service.get_vlm_model(17, "cloud")

    assert resolved == [(17, {"provider": "weknoracloud"})]
    assert configs[0].app_id == "app"
    assert configs[0].app_secret == "secret"
