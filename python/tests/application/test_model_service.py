from threading import Event

import pytest

from rag_agentic.application.audio_transcription import transcribe_audio_for_knowledge
from rag_agentic.application.model_service import (
    BuiltinModelDeleteError,
    ForbiddenModelMutationError,
    InvalidModelCopyError,
    InvalidQuestionGenerationModelError,
    InvalidRerankModelError,
    ModelNotFoundError,
    ModelInUseError,
    ModelService,
    RERANK_MODEL_SOURCE_AUTO,
    RERANK_MODEL_SOURCE_REQUEST,
    RERANK_MODEL_SOURCE_TENANT,
)
from rag_agentic.models.transcription_contracts import (
    TranscriptionResult,
    TranscriptionSegment,
)
from rag_agentic.models.model_usage import ModelUsageResource


class ModelRepository:
    def __init__(
        self, model=None, error=None, models=None, list_error=None,
        create_error=None, update_error=None,
    ):
        self.model = model
        self.error = error
        self.models = models or []
        self.list_error = list_error
        self.create_error = create_error
        self.update_error = update_error
        self.calls = []
        self.list_calls = []
        self.created = []
        self.updated = []
        self.updated_event = Event()

    def create(self, model):
        if self.create_error:
            raise self.create_error
        model.setdefault("id", "created-model")
        self.created.append(dict(model))

    def update(self, model):
        self.updated.append(dict(model))
        self.updated_event.set()
        if self.update_error:
            raise self.update_error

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


class FakeOllamaService:
    def __init__(self, *, pull_error=None, release_pull=None):
        self.pull_error = pull_error
        self.release_pull = release_pull
        self.started = Event()
        self.calls = []

    def pull_model(self, name):
        self.calls.append(name)
        self.started.set()
        if self.release_pull is not None:
            self.release_pull.wait(2)
        if self.pull_error is not None:
            raise self.pull_error


class ModelUsageRepository:
    def __init__(self, *, kb_count=0, agent_count=0, memory=None, error=None):
        self.kb_count = kb_count
        self.agent_count = agent_count
        self.memory = memory
        self.error = error
        self.calls = []

    def count_knowledge_bases(self, tenant_id, model_id):
        self.calls.append(("count_kb", tenant_id, model_id))
        if self.error:
            raise self.error
        return self.kb_count

    def list_knowledge_bases(self, tenant_id, model_id):
        self.calls.append(("list_kb", tenant_id, model_id))
        return [ModelUsageResource("kb", "Docs", ("embedding_model",))]

    def count_agents(self, tenant_id, model_id):
        self.calls.append(("count_agents", tenant_id, model_id))
        return self.agent_count

    def list_agents(self, tenant_id, model_id):
        self.calls.append(("list_agents", tenant_id, model_id))
        return []

    def get_memory_config(self, tenant_id):
        self.calls.append(("memory", tenant_id))
        return self.memory


def test_create_model_marks_remote_active_and_persists_without_pull():
    repository = ModelRepository()
    ollama = FakeOllamaService()
    model = {"tenant_id": 4, "name": "remote-model", "source": "remote"}

    ModelService(repository, ollama_service=ollama).create_model(model)

    assert model["status"] == "active"
    assert model["id"] == "created-model"
    assert repository.created[0]["status"] == "active"
    assert repository.updated == []
    assert ollama.calls == []


def test_create_local_model_detaches_pull_and_persists_final_status():
    repository = ModelRepository()
    release_pull = Event()
    ollama = FakeOllamaService(release_pull=release_pull)
    model = {"tenant_id": 4, "name": "qwen3", "source": "local"}
    service = ModelService(repository, ollama_service=ollama)

    service.create_model(model)

    assert model["status"] == "downloading"
    assert repository.created[0]["status"] == "downloading"
    assert ollama.started.wait(1)
    release_pull.set()
    assert repository.updated_event.wait(1)
    assert repository.updated[0]["status"] == "active"
    assert model["status"] == "active"
    assert ollama.calls == ["qwen3"]


def test_create_local_model_records_failed_download_and_skips_worker_if_create_fails():
    failure = RuntimeError("pull failed")
    repository = ModelRepository()
    ollama = FakeOllamaService(pull_error=failure)
    model = {"tenant_id": 4, "name": "broken-model", "source": "local"}

    ModelService(repository, ollama_service=ollama).create_model(model)

    assert repository.updated_event.wait(1)
    assert repository.updated[0]["status"] == "download_failed"
    assert model["status"] == "download_failed"

    create_error = RuntimeError("database unavailable")
    failed_repository = ModelRepository(create_error=create_error)
    unused_ollama = FakeOllamaService()
    with pytest.raises(RuntimeError, match="database unavailable"):
        ModelService(failed_repository, ollama_service=unused_ollama).create_model(
            {"tenant_id": 4, "name": "not-started", "source": "local"}
        )
    assert unused_ollama.calls == []


def test_create_local_model_treats_final_status_write_as_best_effort():
    repository = ModelRepository(update_error=RuntimeError("database unavailable"))
    ollama = FakeOllamaService()
    model = {"tenant_id": 4, "name": "qwen3", "source": "local"}

    ModelService(repository, ollama_service=ollama).create_model(model)

    assert repository.updated_event.wait(1)
    assert repository.updated[0]["status"] == "active"
    assert model["status"] == "active"


def test_copy_remote_model_keeps_name_and_credentials_but_isolates_parameters():
    source = {
        "id": "source",
        "tenant_id": 7,
        "name": "gpt-4o",
        "display_name": "Production GPT",
        "type": "KnowledgeQA",
        "source": "remote",
        "description": "primary",
        "status": "active",
        "is_default": True,
        "is_builtin": False,
        "parameters": {
            "base_url": "https://api.example.test/v1",
            "api_key": "sk-live",
            "extra_config": {"region": "us", "secret_key": "stored-secret"},
            "spec": {"compat": {"temperature": "0.2"}},
        },
    }
    repository = ModelRepository(model=source)
    ollama = FakeOllamaService()

    copied = ModelService(repository, ollama_service=ollama).copy_model(
        7, " source ", "  Production GPT copy\n"
    )

    assert repository.calls == [(7, "source")]
    assert copied["id"] == "created-model"
    assert copied["tenant_id"] == 7
    assert copied["name"] == "gpt-4o"
    assert copied["display_name"] == "Production GPT copy"
    assert copied["status"] == "active"
    assert copied["is_default"] is False
    assert copied["is_builtin"] is False
    assert copied["parameters"]["api_key"] == "sk-live"
    assert copied["parameters"]["extra_config"]["secret_key"] == "stored-secret"
    assert copied["parameters"] is not source["parameters"]
    assert (
        copied["parameters"]["extra_config"]
        is not source["parameters"]["extra_config"]
    )
    assert ollama.calls == []

    copied["parameters"]["extra_config"]["region"] = "eu"
    assert source["parameters"]["extra_config"]["region"] == "us"


def test_copy_active_local_model_reuses_download_without_starting_pull():
    repository = ModelRepository(
        model={
            "id": "local-source",
            "name": "qwen3:8b",
            "type": "KnowledgeQA",
            "source": "local",
            "status": "active",
            "parameters": {},
        }
    )
    ollama = FakeOllamaService()

    copied = ModelService(repository, ollama_service=ollama).copy_model(
        7, "local-source", "Qwen copy"
    )

    assert copied["status"] == "active"
    assert copied["source"] == "local"
    assert ollama.calls == []
    assert repository.updated == []


def test_copy_incomplete_local_model_uses_background_download_lifecycle():
    repository = ModelRepository(
        model={
            "id": "local-source",
            "name": "qwen3:8b",
            "type": "KnowledgeQA",
            "source": "local",
            "status": "download_failed",
            "parameters": {},
        }
    )
    release_pull = Event()
    ollama = FakeOllamaService(release_pull=release_pull)

    copied = ModelService(repository, ollama_service=ollama).copy_model(
        7, "local-source", "Retry copy"
    )

    assert copied["status"] == "downloading"
    assert ollama.started.wait(1)
    assert ollama.calls == ["qwen3:8b"]
    release_pull.set()
    assert repository.updated_event.wait(1)
    assert repository.updated[0]["status"] == "active"


def test_copy_model_rejects_builtin_missing_and_invalid_display_name():
    repository = ModelRepository(
        model={
            "id": "builtin",
            "name": "gpt-4o",
            "source": "remote",
            "is_builtin": True,
            "parameters": {},
        }
    )
    service = ModelService(repository)

    with pytest.raises(InvalidModelCopyError, match="builtin models"):
        service.copy_model(7, "builtin", "Copy")
    assert repository.created == []

    repository.model = None
    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.copy_model(7, "missing", "Copy")

    with pytest.raises(InvalidModelCopyError, match="display name is required"):
        service.copy_model(7, "builtin", "  \n\t")
    with pytest.raises(InvalidModelCopyError, match="display name is too long"):
        service.copy_model(7, "builtin", "x" * 256)
    with pytest.raises(InvalidModelCopyError, match="model ID cannot be empty"):
        service.copy_model(7, "  ", "Copy")


def test_update_builtin_requires_system_admin_and_persists_runtime_override():
    stored = {
        "id": "builtin-chat",
        "tenant_id": 10000,
        "is_builtin": True,
        "managed_by": "yaml",
    }
    repository = ModelRepository(model=stored)
    service = ModelService(repository)
    update = {"id": "builtin-chat", "tenant_id": 7, "name": "edited"}

    with pytest.raises(ForbiddenModelMutationError, match="system administrators"):
        service.update_model(7, update)
    assert repository.updated == []

    service.update_model(7, update, system_admin=True)

    assert update["tenant_id"] == 10000
    assert update["is_builtin"] is True
    assert update["managed_by"] == ""
    assert repository.updated == [update]


def test_builtin_only_system_admin_cannot_update_tenant_model():
    repository = ModelRepository(
        model={
            "id": "tenant-chat",
            "tenant_id": 7,
            "is_builtin": False,
        }
    )
    service = ModelService(repository)

    with pytest.raises(ForbiddenModelMutationError, match="workspace administrators"):
        service.update_model(
            7,
            {"id": "tenant-chat", "tenant_id": 7, "name": "changed"},
            system_admin=True,
            system_admin_builtin_only=True,
        )

    assert repository.updated == []


def test_workspace_admin_can_update_tenant_model():
    repository = ModelRepository(
        model={
            "id": "tenant-chat",
            "tenant_id": 7,
            "is_builtin": False,
            "managed_by": "tenant",
        }
    )
    update = {
        "id": "tenant-chat",
        "tenant_id": 7,
        "is_builtin": False,
        "managed_by": "tenant",
        "name": "changed",
    }

    ModelService(repository).update_model(7, update)

    assert repository.updated == [update]
    assert update["managed_by"] == "tenant"


def test_update_model_credentials_preserves_omitted_and_blank_fields():
    existing = {
        "id": "tenant-chat",
        "tenant_id": 7,
        "is_builtin": False,
        "parameters": {"api_key": "old-key", "app_secret": "old-secret"},
    }
    repository = ModelRepository(model=existing)

    returned = ModelService(repository).update_model_credentials(
        7, "tenant-chat", api_key=None, app_secret=""
    )

    assert returned is existing
    assert returned["parameters"] == {
        "api_key": "old-key",
        "app_secret": "old-secret",
    }
    assert repository.updated == []


def test_update_model_credentials_persists_changes_and_clears_builtin_management():
    repository = ModelRepository(
        model={
            "id": "builtin-chat",
            "tenant_id": 10000,
            "is_builtin": True,
            "managed_by": "yaml",
            "parameters": {"api_key": "old-key", "app_secret": "old-secret"},
        }
    )

    updated = ModelService(repository).update_model_credentials(
        7,
        "builtin-chat",
        api_key="new-key",
        app_secret="new-secret",
        system_admin=True,
    )

    assert updated["parameters"] == {
        "api_key": "new-key",
        "app_secret": "new-secret",
    }
    assert updated["managed_by"] == ""
    assert repository.updated == [updated]


@pytest.mark.parametrize(
    "model, flags, message",
    [
        (
            {"id": "builtin", "is_builtin": True, "parameters": {}},
            {},
            "system administrators",
        ),
        (
            {"id": "tenant", "is_builtin": False, "parameters": {}},
            {"system_admin": True, "system_admin_builtin_only": True},
            "workspace administrators",
        ),
    ],
)
def test_update_model_credentials_enforces_builtin_and_workspace_permissions(
    model, flags, message
):
    repository = ModelRepository(model=model)

    with pytest.raises(ForbiddenModelMutationError, match=message):
        ModelService(repository).update_model_credentials(
            7, model["id"], api_key="new-key", **flags
        )

    assert repository.updated == []


def test_clear_model_credential_is_idempotent_and_validates_field():
    repository = ModelRepository(
        model={
            "id": "tenant-chat",
            "is_builtin": False,
            "parameters": {"api_key": "", "app_secret": "secret"},
        }
    )
    service = ModelService(repository)

    service.clear_model_credential(7, "tenant-chat", "api_key")
    assert repository.updated == []

    service.clear_model_credential(7, "tenant-chat", "app_secret")
    assert repository.updated[0]["parameters"] == {
        "api_key": "",
        "app_secret": "",
    }

    with pytest.raises(ValueError, match="unknown credential field: password"):
        service.clear_model_credential(7, "tenant-chat", "password")


def test_clear_builtin_credential_requires_system_admin_and_resets_yaml_owner():
    repository = ModelRepository(
        model={
            "id": "builtin-chat",
            "tenant_id": 10000,
            "is_builtin": True,
            "managed_by": "yaml",
            "parameters": {"api_key": "secret"},
        }
    )
    service = ModelService(repository)

    with pytest.raises(ForbiddenModelMutationError, match="system administrators"):
        service.clear_model_credential(7, "builtin-chat", "api_key")
    assert repository.updated == []

    service.clear_model_credential(
        7, "builtin-chat", "api_key", system_admin=True
    )
    assert repository.updated[0]["parameters"]["api_key"] == ""
    assert repository.updated[0]["managed_by"] == ""


def test_get_model_by_id_requires_active_tenant_visible_model():
    active = {"id": "active", "status": "active"}
    repository = ModelRepository(active)
    service = ModelService(repository)

    assert service.get_model_by_id(12, "active") is active
    assert repository.calls == [(12, "active")]

    with pytest.raises(ValueError, match="model ID cannot be empty"):
        service.get_model_by_id(12, "")

    repository.model = None
    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.get_model_by_id(12, "missing")


@pytest.mark.parametrize(
    "status, message",
    [
        ("downloading", "model is currently downloading"),
        ("download_failed", "model download failed"),
        ("unknown", "abnormal model status"),
    ],
)
def test_get_model_by_id_maps_non_active_status_errors(status, message):
    service = ModelService(ModelRepository({"id": "model", "status": status}))

    with pytest.raises(RuntimeError, match=message):
        service.get_model_by_id(12, "model")


def test_list_models_projects_workspace_defaults_without_mutating_repository_rows():
    stored = [
        {"id": "chat-default", "type": "KnowledgeQA", "status": "active", "is_default": True},
        {
            "id": "chat-workspace",
            "type": "KnowledgeQA",
            "status": "active",
            "is_default": False,
            "parameters": {"supports_vision": True},
        },
        {"id": "utility", "type": "KnowledgeQA", "status": "active", "is_default": False},
    ]
    repository = ModelRepository(models=stored)
    service = ModelService(
        repository,
        default_settings_resolver=lambda tenant_id: {
            "chat_model_id": "chat-workspace",
            "utility_model_id": "utility",
            "vlm_model_id": "chat-workspace",
        },
    )

    models = service.list_models(27)

    assert repository.list_calls == [27]
    assert models[0]["is_default"] is False
    assert models[1]["is_default"] is True
    assert models[1]["default_for"] == ["KnowledgeQA", "VLLM"]
    assert models[2]["default_for"] == ["Utility"]
    assert "default_for" not in stored[1]
    assert stored[0]["is_default"] is True


def test_list_models_ignores_unavailable_workspace_defaults_but_propagates_repo_error():
    repository = ModelRepository(models=[{"id": "model", "type": "KnowledgeQA"}])
    service = ModelService(
        repository,
        default_settings_resolver=lambda _tenant_id: (_ for _ in ()).throw(
            RuntimeError("tenant unavailable")
        ),
    )
    assert service.list_models(9)[0]["id"] == "model"

    failure = RuntimeError("database unavailable")
    failed_service = ModelService(ModelRepository(list_error=failure))
    with pytest.raises(RuntimeError, match="database unavailable") as caught:
        failed_service.list_models(9)
    assert caught.value is failure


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


def test_validate_question_generation_model_requires_active_tenant_chat_model():
    repository = ModelRepository(
        {"id": "chat", "type": "KnowledgeQA", "status": "active"}
    )
    service = ModelService(repository)

    assert service.validate_question_generation_model(42, " chat ") == "chat"
    assert service.validate_question_generation_model(42, "") == ""
    assert repository.calls == [(42, "chat")]

    for row in (
        None,
        {"id": "inactive", "type": "KnowledgeQA", "status": "downloading"},
        {"id": "embedding", "type": "Embedding", "status": "active"},
    ):
        with pytest.raises(InvalidQuestionGenerationModelError):
            ModelService(ModelRepository(row)).validate_question_generation_model(
                42, "requested"
            )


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


def test_get_rerank_model_maps_tenant_row_and_resolves_cloud_credentials():
    row = {
        "id": "rerank-row",
        "name": "rerank-model",
        "source": "remote",
        "type": "Rerank",
        "status": "active",
        "parameters": {
            "base_url": "https://rerank.example.test/v1",
            "api_key": "model-key",
            "provider": "weknoracloud",
            "app_id": "model-app",
            "app_secret": "encrypted-secret",
            "extra_config": {"remote_model_name": "deployment-reranker"},
            "custom_headers": {"X-Tenant": "workspace"},
            "spec": {"protocol": "weknoracloud-rerank"},
        },
    }
    repository = ModelRepository(row)
    configs = []
    credentials_calls = []
    reranker = object()
    service = ModelService(
        repository,
        reranker_factory=lambda config: configs.append(config) or reranker,
        secret_decryptor=lambda value: f"decrypted:{value}",
        cloud_credentials_resolver=lambda tenant_id, parameters: (
            credentials_calls.append((tenant_id, parameters))
            or ("workspace-app", "workspace-secret")
        ),
    )

    assert service.get_rerank_model(42, "rerank-row") is reranker
    assert repository.calls == [(42, "rerank-row")]
    assert configs[0].model_id == "rerank-row"
    assert configs[0].model_name == "rerank-model"
    assert configs[0].source == "remote"
    assert configs[0].base_url == "https://rerank.example.test/v1"
    assert configs[0].api_key == "model-key"
    assert configs[0].provider == "weknoracloud"
    assert configs[0].extra_config == {"remote_model_name": "deployment-reranker"}
    assert configs[0].custom_headers == {"X-Tenant": "workspace"}
    assert configs[0].spec == {"protocol": "weknoracloud-rerank"}
    assert configs[0].app_id == "model-app"
    assert configs[0].app_secret == "decrypted:encrypted-secret"
    assert credentials_calls == []  # row credentials take precedence


def test_get_rerank_model_uses_tenant_cloud_credentials_when_row_is_unset():
    row = {
        "id": "cloud-rerank",
        "name": "rerank-model",
        "source": "remote",
        "status": "active",
        "parameters": {"provider": "weknoracloud"},
    }
    configs = []
    service = ModelService(
        ModelRepository(row),
        reranker_factory=lambda config: configs.append(config) or object(),
        cloud_credentials_resolver=lambda _tenant_id, _parameters: (
            "workspace-app",
            "workspace-secret",
        ),
    )

    service.get_rerank_model(7, "cloud-rerank")

    assert configs[0].app_id == "workspace-app"
    assert configs[0].app_secret == "workspace-secret"


def test_get_rerank_model_rejects_empty_missing_and_inactive_models():
    repository = ModelRepository(
        {"id": "inactive", "status": "downloading", "parameters": {}}
    )
    service = ModelService(repository, reranker_factory=lambda _config: object())

    with pytest.raises(ValueError, match="model ID cannot be empty"):
        service.get_rerank_model(42, "")
    assert repository.calls == []

    with pytest.raises(ValueError, match="not active"):
        service.get_rerank_model(42, "inactive")

    service = ModelService(ModelRepository())
    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.get_rerank_model(42, "missing")


def test_get_rerank_model_propagates_repository_and_factory_failures():
    repository_error = RuntimeError("database unavailable")
    service = ModelService(ModelRepository(error=repository_error))
    with pytest.raises(RuntimeError, match="database unavailable") as caught:
        service.get_rerank_model(42, "rerank-row")
    assert caught.value is repository_error

    row = {"id": "rerank-row", "name": "model", "status": "active", "parameters": {}}
    factory_error = RuntimeError("unsupported protocol")
    service = ModelService(
        ModelRepository(row),
        reranker_factory=lambda _config: (_ for _ in ()).throw(factory_error),
    )
    with pytest.raises(RuntimeError, match="unsupported protocol") as caught:
        service.get_rerank_model(42, "rerank-row")
    assert caught.value is factory_error


@pytest.mark.parametrize(
    "parameters, message",
    [
        (["invalid"], "parameters must be an object"),
        ({"extra_config": {"region": 1}}, "extra_config must contain string values"),
        ({"custom_headers": {"X-Model": 2}}, "custom_headers must contain string values"),
        ({"spec": []}, "spec must be an object"),
        ({"provider": 17}, "provider must be a string"),
    ],
)
def test_get_rerank_model_rejects_malformed_persisted_configuration(parameters, message):
    row = {"id": "rerank-row", "status": "active", "parameters": parameters}
    service = ModelService(
        ModelRepository(row), reranker_factory=lambda _config: object()
    )

    with pytest.raises(ValueError, match=message):
        service.get_rerank_model(42, "rerank-row")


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
    assert blocks[0].locator["start_ms"] == 250
    assert blocks[0].locator["end_ms"] == 1500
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


def test_get_chat_model_maps_row_fields_and_resolves_cloud_credentials():
    row = {
        "id": "chat-row",
        "name": "chat-deployment",
        "source": "remote",
        "status": "inactive",
        "parameters": {
            "base_url": "https://chat.example.test/v1",
            "api_key": "token",
            "provider": "weknoracloud",
            "max_concurrency": 4,
            "app_secret": "encrypted",
            "extra_config": {"remote_model_name": "remote-chat"},
            "custom_headers": {"X-Tenant": "workspace"},
            "spec": {"api": "openai-completions"},
        },
    }
    repository = ModelRepository(row)
    configs = []
    model = object()
    service = ModelService(
        repository,
        chat_model_factory=lambda config: configs.append(config) or model,
        secret_decryptor=lambda value: f"decrypted:{value}",
        cloud_credentials_resolver=lambda tenant_id, parameters: (
            "workspace-app",
            "workspace-secret",
        ),
    )

    assert service.get_chat_model(17, "chat-row") is model

    assert repository.calls == [(17, "chat-row")]
    assert configs[0].model_id == "chat-row"
    assert configs[0].model_name == "chat-deployment"
    assert configs[0].source == "remote"
    assert configs[0].base_url == "https://chat.example.test/v1"
    assert configs[0].api_key == "token"
    assert configs[0].provider == "weknoracloud"
    assert configs[0].max_concurrency == 4
    assert configs[0].extra_config == {"remote_model_name": "remote-chat"}
    assert configs[0].custom_headers == {"X-Tenant": "workspace"}
    assert configs[0].spec == {"api": "openai-completions"}
    assert configs[0].app_id == "workspace-app"
    assert configs[0].app_secret == "decrypted:encrypted"


def test_get_chat_model_rejects_empty_and_missing_ids_and_propagates_repo_errors():
    repository = ModelRepository()
    service = ModelService(repository, chat_model_factory=lambda _config: object())

    with pytest.raises(ValueError, match="model ID cannot be empty"):
        service.get_chat_model(42, "")
    with pytest.raises(ModelNotFoundError, match="model not found"):
        service.get_chat_model(42, "missing")
    assert repository.calls == [(42, "missing")]

    failure = RuntimeError("database unavailable")
    service = ModelService(
        ModelRepository(error=failure), chat_model_factory=lambda _config: object()
    )
    with pytest.raises(RuntimeError, match="database unavailable") as caught:
        service.get_chat_model(42, "chat-row")
    assert caught.value is failure


def test_get_chat_model_propagates_provider_construction_errors():
    failure = ValueError("unsupported chat API")
    service = ModelService(
        ModelRepository({"id": "chat-row", "parameters": {}}),
        chat_model_factory=lambda _config: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(ValueError, match="unsupported chat API") as caught:
        service.get_chat_model(42, "chat-row")

    assert caught.value is failure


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


def test_embedding_model_identity_uses_name_endpoint_and_dimension():
    row = {
        "id": "embed-row",
        "name": "text-embedding-3-small",
        "source": "remote",
        "status": "active",
        "parameters": {
            "base_url": "https://embedding.example.test/v1",
            "embedding_parameters": {"dimension": 1536},
        },
    }
    repository = ModelRepository(row)
    identity = ModelService(repository).resolve_embedding_identity(18, "embed-row")

    assert identity.key == "text-embedding-3-small|https://embedding.example.test/v1|1536"
    assert identity.dimension == 1536
    assert repository.calls == [(18, "embed-row")]


def test_get_embedding_model_maps_config_and_resolves_cloud_secret():
    row = {
        "id": "embed-row",
        "name": "embedding-deployment",
        "source": "remote",
        "status": "active",
        "parameters": {
            "base_url": "https://embedding.example.test/v1",
            "api_key": "token",
            "provider": "weknoracloud",
            "app_secret": "encrypted",
            "embedding_parameters": {
                "dimension": 768,
                "truncate_prompt_tokens": 32,
                "supports_dimension_override": True,
            },
        },
    }
    repository = ModelRepository(row)
    configs = []
    model = object()
    service = ModelService(
        repository,
        embedding_factory=lambda config: configs.append(config) or model,
        secret_decryptor=lambda value: f"decrypted:{value}",
        cloud_credentials_resolver=lambda _tenant_id, _parameters: (
            "workspace-app",
            "workspace-secret",
        ),
    )

    assert service.get_embedding_model_for_tenant(18, "embed-row") is model
    assert repository.calls == [(18, "embed-row")]
    assert configs[0].model_id == "embed-row"
    assert configs[0].model_name == "embedding-deployment"
    assert configs[0].base_url == "https://embedding.example.test/v1"
    assert configs[0].dimensions == 768
    assert configs[0].truncate_prompt_tokens == 32
    assert configs[0].supports_dimension_override is True
    assert configs[0].app_id == "workspace-app"
    assert configs[0].app_secret == "decrypted:encrypted"


@pytest.mark.parametrize(
    "row, model_id, error, message",
    [
        (None, "missing", ModelNotFoundError, "model not found"),
        ({"id": "inactive", "status": "downloading"}, "inactive", ValueError, "not active"),
    ],
)
def test_embedding_model_requires_active_tenant_visible_model(row, model_id, error, message):
    repository = ModelRepository(row)
    service = ModelService(repository)

    with pytest.raises(error, match=message):
        service.get_embedding_model(18, model_id)

    assert repository.calls == [(18, model_id)]


def test_embedding_query_adapter_marks_query_context_and_checks_cancellation():
    from rag_agentic.application.knowledge_search_candidates import (
        ModelServiceQueryEmbeddingProvider,
    )
    from rag_agentic.application.knowledge_search_plan import KnowledgeBaseSearchInfo
    from rag_agentic.models.embedding_context import current_embed_input_type
    from rag_agentic.models.embedding_contracts import EmbedInputType

    class Embedder:
        def embed(self, _text, *, cancellation_event=None):
            return [1.0, 2.0]

        def accepts_images(self):
            return True

    class Service:
        def get_embedding_model_for_tenant(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (19, "embed")
            return Embedder()

    provider = ModelServiceQueryEmbeddingProvider(Service())
    kb = KnowledgeBaseSearchInfo("kb", 19, embedding_model_id="embed")
    assert provider.embed_query(19, kb, "query") == (1.0, 2.0)
    assert current_embed_input_type() == EmbedInputType.DOCUMENT
    assert provider.accepts_images(kb)

    event = Event()
    event.set()
    from rag_agentic.application.knowledge_search_fanout import RetrievalCancelledError

    with pytest.raises(RetrievalCancelledError, match="cancelled"):
        provider.embed_query(19, kb, "query", event)


def test_delete_model_blocks_references_and_preserves_full_usage_details():
    repository = ModelRepository({"id": "model", "is_builtin": False})
    repository.deleted = []
    repository.delete = lambda tenant_id, model_id: repository.deleted.append((tenant_id, model_id))
    usage = ModelUsageRepository(kb_count=80, agent_count=12)

    with pytest.raises(ModelInUseError) as error:
        ModelService(repository, usage_repository=usage).delete_model(7, "model")

    assert str(error.value) == (
        "model is used by 80 knowledge base(s) and 12 agent(s); "
        "reconfigure or remove those references before deleting"
    )
    assert error.value.details.knowledge_base_total == 80
    assert error.value.details.knowledge_bases[0].name == "Docs"
    assert error.value.details.agent_total == 12
    assert repository.deleted == []
    assert usage.calls == [
        ("count_kb", 7, "model"), ("list_kb", 7, "model"),
        ("count_agents", 7, "model"), ("list_agents", 7, "model"),
        ("memory", 7),
    ]


def test_delete_model_checks_both_memory_pins_even_when_memory_is_disabled():
    repository = ModelRepository({"id": "memory-model", "is_builtin": False})
    repository.deleted = []
    repository.delete = lambda tenant_id, model_id: repository.deleted.append(model_id)
    usage = ModelUsageRepository(memory={
        "enabled": False,
        "embedding_model_id": " memory-model ",
        "extract_model_id": "memory-model",
    })

    with pytest.raises(ModelInUseError) as error:
        ModelService(repository, usage_repository=usage).delete_model(7, "memory-model")

    assert error.value.details.long_term_memory.bindings == (
        "embedding_model", "extract_model"
    )
    assert "long-term memory" in str(error.value)
    assert repository.deleted == []


def test_delete_model_fails_closed_on_usage_error_and_deletes_only_when_unused():
    failure = RuntimeError("usage lookup failed")
    repository = ModelRepository({"id": "model", "is_builtin": False})
    repository.deleted = []
    repository.delete = lambda tenant_id, model_id: repository.deleted.append(model_id)
    with pytest.raises(RuntimeError, match="usage lookup failed"):
        ModelService(repository, usage_repository=ModelUsageRepository(error=failure)).delete_model(7, "model")
    assert repository.deleted == []

    ModelService(repository, usage_repository=ModelUsageRepository()).delete_model(7, "model")
    assert repository.deleted == ["model"]


def test_delete_model_rejects_builtin_missing_model_and_unconfigured_guard():
    with pytest.raises(BuiltinModelDeleteError, match="builtin models cannot be deleted"):
        ModelService(
            ModelRepository({"id": "builtin", "is_builtin": True}),
            usage_repository=ModelUsageRepository(),
        ).delete_model(7, "builtin")
    with pytest.raises(ModelNotFoundError):
        ModelService(ModelRepository(), usage_repository=ModelUsageRepository()).delete_model(7, "missing")
    with pytest.raises(RuntimeError, match="usage repository is required"):
        ModelService(ModelRepository({"id": "model"})).delete_model(7, "model")
