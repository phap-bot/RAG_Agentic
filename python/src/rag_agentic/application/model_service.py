"""Tenant-scoped model lookup and construction for application workflows."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from threading import Thread
from typing import Any, Callable, Mapping, MutableMapping, Protocol

from rag_agentic.application.audio_transcription import Transcriber
from rag_agentic.application.governed_media import (
    GovernedASR,
    GovernedEmbedder,
    GovernedReranker,
    GovernedVLM,
    MediaGovernanceRepository,
)
from rag_agentic.models.transcription_runtime import (
    TranscriptionConfig,
    config_from_model,
    create_remote_transcriber,
)
from rag_agentic.models.chat_runtime import (
    ChatConfig,
    config_from_model as chat_config_from_model,
    create_chat_model,
)
from rag_agentic.models.default_settings import DefaultSettings
from rag_agentic.models.embedding_runtime import (
    EmbeddingConfig,
    config_from_model as embedding_config_from_model,
    create_local_ollama_embedder,
    create_remote_embedder,
)
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.rerank_runtime import RerankConfig, create_remote_reranker
from rag_agentic.models.tool_images import ToolImageDescriber, adapt_vlm_tool_image_describer
from rag_agentic.models.vlm_runtime import VLMConfig, create_vlm
from rag_agentic.models.model_usage import (
    EMBEDDING_MODEL,
    EXTRACT_MODEL,
    ModelUsageDetails,
    ModelUsageMemory,
    ModelUsageResource,
)

logger = logging.getLogger(__name__)


class ModelRepository(Protocol):
    def create(self, model: Mapping[str, Any]) -> None: ...

    def get_by_id(
        self, tenant_id: int, model_id: str
    ) -> Mapping[str, Any] | None: ...

    def list_for_tenant(self, tenant_id: int) -> list[Mapping[str, Any]]: ...

    def update(self, model: Mapping[str, Any]) -> None: ...

    def delete(self, tenant_id: int, model_id: str) -> None: ...


class ModelUsageRepository(Protocol):
    def count_knowledge_bases(self, tenant_id: int, model_id: str) -> int: ...

    def list_knowledge_bases(
        self, tenant_id: int, model_id: str
    ) -> list[ModelUsageResource]: ...

    def count_agents(self, tenant_id: int, model_id: str) -> int: ...

    def list_agents(
        self, tenant_id: int, model_id: str
    ) -> list[ModelUsageResource]: ...

    def get_memory_config(self, tenant_id: int) -> Mapping[str, Any] | None: ...


class ModelNotFoundError(LookupError):
    """The tenant-scoped model repository returned no model row."""

    def __init__(self):
        super().__init__("model not found")


class ModelInUseError(RuntimeError):
    """Model deletion is blocked by active tenant-scoped references."""

    def __init__(self, message: str, details: ModelUsageDetails) -> None:
        super().__init__(message)
        self.details = details


class BuiltinModelDeleteError(ValueError):
    """Builtin models are managed by the platform and cannot be deleted."""


class InvalidModelCopyError(ValueError):
    """The requested model copy violates model naming or ownership rules."""


class ForbiddenModelMutationError(PermissionError):
    """The caller cannot change this tenant or platform model."""


MODEL_DISPLAY_NAME_MAX_LEN = 255


class InvalidRerankModelError(ValueError):
    """An explicitly requested model is not an active rerank model."""


class InvalidQuestionGenerationModelError(ValueError):
    """An explicit question model is not an active tenant chat model."""


@dataclass(frozen=True)
class RerankModelSelection:
    """Persisted model choice and the source that selected it."""

    model_id: str = ""
    source: str = ""


RERANK_MODEL_SOURCE_REQUEST = "request"
RERANK_MODEL_SOURCE_TENANT = "tenant"
RERANK_MODEL_SOURCE_AUTO = "auto"


def _pick_default_rerank_model(
    models: list[Mapping[str, Any]],
) -> Mapping[str, Any] | None:
    """Mirror Go's active-model selection priority for the Rerank type."""
    first_active = None
    deployment_default = None
    for model in models:
        if model.get("type") != "Rerank" or model.get("status") != "active":
            continue
        if "Rerank" in (model.get("default_for") or ()):
            return model
        if deployment_default is None and model.get("is_default") is True:
            deployment_default = model
        if first_active is None:
            first_active = model
    return deployment_default or first_active


TranscriberFactory = Callable[[TranscriptionConfig], Transcriber]
RerankerFactory = Callable[[RerankConfig], Any]
VLMFactory = Callable[[VLMConfig], Any]
VLMCloudCredentialsResolver = Callable[[int, Mapping[str, Any]], tuple[str, str] | None]
VLMSecretDecryptor = Callable[[str], str]
EmbeddingFactory = Callable[[EmbeddingConfig], Any]
ChatModelFactory = Callable[[ChatConfig], Any]
DefaultSettingsResolver = Callable[
    [int], DefaultSettings | Mapping[str, Any] | None
]


def _model_parameters(model: Mapping[str, Any]) -> Mapping[str, Any]:
    parameters = model.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        raise ValueError("model parameters must be an object")
    return parameters


def _model_string(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    return value


def _model_integer(value: Any, field_name: str) -> int:
    if value is None:
        return 0
    if type(value) is not int or not -(1 << 63) <= value <= (1 << 63) - 1:
        raise ValueError(f"{field_name} must be an integer")
    return value


def _sanitize_model_display_name(value: str) -> str:
    """Match Go's log sanitizer: flatten newlines/tabs and drop C0 controls."""
    return "".join(
        " " if character in "\r\n\t" else character
        for character in value
        if ord(character) >= 32 or character in "\r\n\t"
    )


def _require_model_credential_access(
    model: Mapping[str, Any],
    *,
    system_admin: bool,
    system_admin_builtin_only: bool,
) -> None:
    if model.get("is_builtin") is True:
        if not system_admin:
            raise ForbiddenModelMutationError(
                "only system administrators can modify builtin model credentials"
            )
    elif system_admin_builtin_only:
        raise ForbiddenModelMutationError(
            "only workspace administrators can modify workspace model credentials"
        )


@dataclass(frozen=True, slots=True)
class EmbeddingModelIdentity:
    """Resolved embedding identity and configured output dimension."""

    key: str
    dimension: int


class ModelService:
    """Resolve tenant-scoped model rows and construct provider runtimes."""

    def __init__(
        self,
        repository: ModelRepository,
        *,
        transcriber_factory: TranscriberFactory | None = None,
        reranker_factory: RerankerFactory | None = None,
        vlm_factory: VLMFactory | None = None,
        cloud_credentials_resolver: VLMCloudCredentialsResolver | None = None,
        secret_decryptor: VLMSecretDecryptor | None = None,
        vlm_cloud_credentials_resolver: VLMCloudCredentialsResolver | None = None,
        vlm_secret_decryptor: VLMSecretDecryptor | None = None,
        embedding_factory: EmbeddingFactory | None = None,
        chat_model_factory: ChatModelFactory | None = None,
        default_settings_resolver: DefaultSettingsResolver | None = None,
        ollama_service: OllamaService | None = None,
        usage_repository: ModelUsageRepository | None = None,
        model_governance_repository: MediaGovernanceRepository | None = None,
    ) -> None:
        self._repository = repository
        self._usage_repository = usage_repository
        self._model_governance_repository = model_governance_repository
        self._transcriber_factory = transcriber_factory or create_remote_transcriber
        self._reranker_factory = reranker_factory or create_remote_reranker
        self._vlm_factory = vlm_factory or create_vlm
        self._cloud_credentials_resolver = (
            cloud_credentials_resolver or vlm_cloud_credentials_resolver
        )
        self._secret_decryptor = (
            secret_decryptor or vlm_secret_decryptor or (lambda value: value)
        )
        self._embedding_factory = embedding_factory
        repository_settings_resolver = getattr(
            repository, "get_workspace_default_settings", None
        )
        self._default_settings_resolver = default_settings_resolver or (
            repository_settings_resolver
            if callable(repository_settings_resolver)
            else None
        )
        self._ollama_service = ollama_service or OllamaService()
        self._chat_model_factory = chat_model_factory or (
            lambda config: create_chat_model(
                config, ollama_service=self._ollama_service
            )
        )

    def delete_model(self, tenant_id: int, model_id: str) -> None:
        """Soft-delete an unused model, preserving Go's reference guard."""
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load model before deletion model_id=%s", model_id
            )
            raise
        if model is None:
            raise ModelNotFoundError()
        if model.get("is_builtin") is True:
            raise BuiltinModelDeleteError("builtin models cannot be deleted")
        if self._usage_repository is None:
            raise RuntimeError("model usage repository is required to delete models")

        usage_repo = self._usage_repository
        try:
            kb_total = usage_repo.count_knowledge_bases(tenant_id, model_id)
            knowledge_bases = (
                tuple(usage_repo.list_knowledge_bases(tenant_id, model_id))
                if kb_total > 0
                else ()
            )
            agent_total = usage_repo.count_agents(tenant_id, model_id)
            agents = (
                tuple(usage_repo.list_agents(tenant_id, model_id))
                if agent_total > 0
                else ()
            )
            memory_config = usage_repo.get_memory_config(tenant_id)
        except Exception:
            logger.exception("failed to inspect model references model_id=%s", model_id)
            raise

        memory_bindings = []
        if memory_config is not None:
            embedding_id = memory_config.get("embedding_model_id", "")
            extract_id = memory_config.get("extract_model_id", "")
            if isinstance(embedding_id, str) and embedding_id.strip() == model_id:
                memory_bindings.append(EMBEDDING_MODEL)
            if isinstance(extract_id, str) and extract_id.strip() == model_id:
                memory_bindings.append(EXTRACT_MODEL)
        details = ModelUsageDetails(
            knowledge_bases=knowledge_bases,
            agents=agents,
            long_term_memory=ModelUsageMemory(tuple(memory_bindings)),
            knowledge_base_total=kb_total,
            agent_total=agent_total,
        )
        if details.in_use():
            effective_kb_total = kb_total or len(knowledge_bases)
            effective_agent_total = agent_total or len(agents)
            raise ModelInUseError(
                _format_model_in_use_message(
                    effective_kb_total, effective_agent_total, bool(memory_bindings)
                ),
                details,
            )
        self._repository.delete(tenant_id, model_id)

    def create_model(self, model: Mapping[str, Any]) -> None:
        """Persist a model and asynchronously pull local Ollama models.

        Remote model rows become active immediately. All other sources follow
        Go's local-model path: persist as downloading, pull in a detached
        worker, then persist active/download_failed status.
        """
        record = dict(model)
        source = record.get("source")
        record["status"] = "active" if source == "remote" else "downloading"
        if isinstance(model, MutableMapping):
            model["status"] = record["status"]

        self._repository.create(record)
        if isinstance(model, MutableMapping):
            model.update(record)
        if source != "remote":
            target = model if isinstance(model, MutableMapping) else record
            Thread(
                target=self._download_model_async,
                args=(record, target),
                name=f"ollama-model-pull-{record.get('id', 'new')}",
                daemon=True,
            ).start()

    def copy_model(
        self, tenant_id: int, source_id: str, display_name: str
    ) -> MutableMapping[str, Any]:
        """Copy a tenant model while retaining its provider name and credentials.

        Runtime parameters are deep-copied so modifying the new configuration
        cannot mutate the source model. Built-ins stay read-only. Active local
        models reuse the already downloaded artifact; incomplete local copies
        use the same background pull lifecycle as model creation.
        """
        if not isinstance(source_id, str):
            raise InvalidModelCopyError("model ID must be a string")
        source_id = source_id.strip()
        if not source_id:
            raise InvalidModelCopyError("model ID cannot be empty")
        if not isinstance(display_name, str):
            raise InvalidModelCopyError("display name must be a string")
        display_name = _sanitize_model_display_name(display_name).strip()
        if not display_name:
            raise InvalidModelCopyError("display name is required")
        if len(display_name) > MODEL_DISPLAY_NAME_MAX_LEN:
            raise InvalidModelCopyError("display name is too long")

        try:
            source = self._repository.get_by_id(tenant_id, source_id)
        except Exception:
            logger.exception(
                "failed to load model for copy model_id=%s tenant_id=%s",
                source_id,
                tenant_id,
            )
            raise
        if source is None:
            raise ModelNotFoundError()
        if source.get("is_builtin") is True:
            raise InvalidModelCopyError("builtin models cannot be copied")

        parameters = source.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        model: MutableMapping[str, Any] = {
            "tenant_id": tenant_id,
            "name": source.get("name", ""),
            "display_name": display_name,
            "type": source.get("type", ""),
            "source": source.get("source", ""),
            "description": source.get("description", ""),
            "parameters": deepcopy(dict(parameters)),
            "is_default": False,
            "is_builtin": False,
            "managed_by": "",
        }

        if model["source"] != "local" or source.get("status") == "active":
            model["status"] = "active"
            self._repository.create(model)
        else:
            self.create_model(model)
        return model

    def update_model(
        self,
        tenant_id: int,
        model: Mapping[str, Any],
        *,
        system_admin: bool = False,
        system_admin_builtin_only: bool = False,
    ) -> None:
        """Persist model changes while protecting platform and tenant ownership.

        ``system_admin_builtin_only`` represents a system administrator who
        passed the system-admin route gate without workspace-admin privileges.
        The API boundary supplies these flags from its authenticated caller.
        """
        record = dict(model)
        model_id = str(record.get("id") or "")
        try:
            existing = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load model before update model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise

        if existing is not None:
            if existing.get("is_builtin") is True:
                if not system_admin:
                    raise ForbiddenModelMutationError(
                        "only system administrators can update builtin models"
                    )
                # UI edits override YAML-managed defaults; keep the shared
                # platform tenant and stop startup reconciliation replacing it.
                record["tenant_id"] = existing.get(
                    "tenant_id", record.get("tenant_id")
                )
                record["is_builtin"] = True
                record["managed_by"] = ""
            elif system_admin_builtin_only:
                raise ForbiddenModelMutationError(
                    "only workspace administrators can update workspace models"
                )

        # Go mutates the entity before issuing the write; preserve that
        # observable behavior if the repository update subsequently fails.
        if isinstance(model, MutableMapping):
            model.update(record)
        try:
            self._repository.update(record)
        except Exception:
            logger.exception(
                "failed to update model model_id=%s tenant_id=%s", model_id, tenant_id
            )
            raise

    def update_model_credentials(
        self,
        tenant_id: int,
        model_id: str,
        api_key: str | None = None,
        app_secret: str | None = None,
        *,
        system_admin: bool = False,
        system_admin_builtin_only: bool = False,
    ) -> Mapping[str, Any]:
        """Set non-empty model credentials; omitted and blank values preserve them."""
        try:
            existing = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load model credentials model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if existing is None:
            raise ModelNotFoundError()
        _require_model_credential_access(
            existing,
            system_admin=system_admin,
            system_admin_builtin_only=system_admin_builtin_only,
        )

        record = dict(existing)
        parameters = record.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        updated_parameters = dict(parameters)
        changed = False
        for field, value in (("api_key", api_key), ("app_secret", app_secret)):
            if value is not None and value != "" and value != updated_parameters.get(field, ""):
                updated_parameters[field] = value
                changed = True
        if not changed:
            return existing

        record["parameters"] = updated_parameters
        if record.get("is_builtin") is True:
            # Credential edits are runtime overrides of YAML-managed values.
            record["managed_by"] = ""
        try:
            self._repository.update(record)
        except Exception:
            logger.exception("failed to update model credentials model_id=%s", model_id)
            raise
        logger.info("model credentials updated model_id=%s", model_id)
        return record

    def clear_model_credential(
        self,
        tenant_id: int,
        model_id: str,
        field: str,
        *,
        system_admin: bool = False,
        system_admin_builtin_only: bool = False,
    ) -> None:
        """Clear one stored credential field; clearing an empty field is idempotent."""
        try:
            existing = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load model credential model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if existing is None:
            raise ModelNotFoundError()
        _require_model_credential_access(
            existing,
            system_admin=system_admin,
            system_admin_builtin_only=system_admin_builtin_only,
        )

        if field not in {"api_key", "app_secret"}:
            raise ValueError(f"unknown credential field: {field}")
        record = dict(existing)
        parameters = record.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        updated_parameters = dict(parameters)
        if not updated_parameters.get(field, ""):
            return

        updated_parameters[field] = ""
        record["parameters"] = updated_parameters
        if record.get("is_builtin") is True:
            record["managed_by"] = ""
        try:
            self._repository.update(record)
        except Exception:
            logger.exception(
                "failed to clear model credential model_id=%s field=%s",
                model_id,
                field,
            )
            raise
        logger.info("model credential cleared model_id=%s field=%s", model_id, field)

    def _download_model_async(
        self, record: MutableMapping[str, Any], target: MutableMapping[str, Any]
    ) -> None:
        try:
            self._ollama_service.pull_model(str(record.get("name") or ""))
            status = "active"
        except Exception:
            logger.exception("failed to download local model name=%s", record.get("name"))
            status = "download_failed"
        record["status"] = status
        target["status"] = status
        try:
            self._repository.update(record)
        except Exception:
            # Go's background worker also treats the final status write as
            # best-effort; do not turn a completed Ollama pull into a request error.
            logger.exception("failed to persist local model status id=%s", record.get("id"))
        else:
            target.update(record)

    def get_model_by_id(self, tenant_id: int, model_id: str) -> Mapping[str, Any]:
        """Return an active tenant-visible model or the Go-compatible status error."""
        if model_id == "":
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load model model_id=%s tenant_id=%s", model_id, tenant_id
            )
            raise
        if model is None:
            raise ModelNotFoundError()
        status = model.get("status")
        if status == "active":
            return model
        if status == "downloading":
            raise RuntimeError("model is currently downloading")
        if status == "download_failed":
            raise RuntimeError("model download failed")
        raise RuntimeError("abnormal model status")

    def list_models(self, tenant_id: int) -> list[Mapping[str, Any]]:
        """List tenant-visible models with non-persistent workspace defaults."""
        try:
            stored_models = self._repository.list_for_tenant(tenant_id)
        except Exception:
            logger.exception("failed to list models tenant_id=%s", tenant_id)
            raise
        models = [dict(model) for model in stored_models]
        if self._default_settings_resolver is not None:
            try:
                settings = DefaultSettings.from_value(
                    self._default_settings_resolver(tenant_id)
                )
            except Exception:
                # Go treats workspace settings as an optional listing overlay;
                # a tenant lookup/JSON error must not hide the model list.
                logger.warning(
                    "failed to resolve workspace model defaults tenant_id=%s",
                    tenant_id,
                    exc_info=True,
                )
                settings = None
            if settings is not None:
                settings.apply_model_defaults(models)
        return models

    def get_chat_model(self, tenant_id: int, model_id: str):
        """Build a tenant-visible chat client, matching Go's GetChatModel.

        Like the Go path, this lookup does not require an active status; the
        tenant-scoped repository and selected provider determine whether the
        model can be constructed.
        """
        if not model_id:
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load chat model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            logger.error("chat model not found model_id=%s tenant_id=%s", model_id, tenant_id)
            raise ModelNotFoundError()

        parameters = _model_parameters(model)
        app_id = _model_string(parameters.get("app_id"), "model app_id")
        app_secret = _model_string(parameters.get("app_secret"), "model app_secret")
        if app_secret:
            app_secret = self._secret_decryptor(app_secret)
        provider = _model_string(parameters.get("provider"), "model provider").casefold()
        if (
            provider in {"weknoracloud", "weknora-cloud"}
            and (not app_id or not app_secret)
            and self._cloud_credentials_resolver is not None
        ):
            credentials = self._cloud_credentials_resolver(tenant_id, parameters)
            if credentials is not None:
                app_id = app_id or credentials[0]
                app_secret = app_secret or credentials[1]

        config = chat_config_from_model(model, app_id, app_secret)
        if config is None:
            raise ModelNotFoundError()
        logger.info(
            "initializing chat model model_id=%s tenant_id=%s source=%s",
            model_id,
            tenant_id,
            config.source,
        )
        try:
            return self._chat_model_factory(config)
        except Exception:
            logger.exception(
                "failed to initialize chat model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise

    def resolve_rerank_model(
        self,
        tenant_id: int,
        requested_model_id: str = "",
        configured_model_id: str = "",
    ) -> RerankModelSelection:
        """Select the rerank model using request, tenant, then active default.

        A caller-specified ID is strict: it must be tenant-visible, active,
        and have type ``Rerank``. Tenant-pinned IDs retain Go's legacy
        behavior and are returned without an eager repository lookup. Default
        discovery is best effort so retrieval can continue without reranking
        if listing models fails.
        """
        if requested_model_id:
            try:
                model = self._repository.get_by_id(tenant_id, requested_model_id)
            except Exception as exc:
                raise InvalidRerankModelError(
                    f"rerank model {requested_model_id!r} not found or not active"
                ) from exc
            if model is None or model.get("status") != "active":
                raise InvalidRerankModelError(
                    f"rerank model {requested_model_id!r} not found or not active"
                )
            model_type = str(model.get("type", ""))
            if model_type != "Rerank":
                raise InvalidRerankModelError(
                    f"model {requested_model_id!r} is a {model_type} model, "
                    "not a rerank model"
                )
            return RerankModelSelection(
                model_id=str(model.get("id") or requested_model_id),
                source=RERANK_MODEL_SOURCE_REQUEST,
            )

        if configured_model_id:
            return RerankModelSelection(
                model_id=configured_model_id,
                source=RERANK_MODEL_SOURCE_TENANT,
            )

        try:
            models = self._repository.list_for_tenant(tenant_id)
        except Exception:
            logger.warning(
                "failed to auto-detect rerank model tenant_id=%s; retrieval can "
                "continue without reranking",
                tenant_id,
                exc_info=True,
            )
            return RerankModelSelection()

        model = _pick_default_rerank_model(models)
        if model is None:
            return RerankModelSelection()
        model_id = str(model.get("id", ""))
        if not model_id:
            return RerankModelSelection()
        return RerankModelSelection(model_id, RERANK_MODEL_SOURCE_AUTO)

    def validate_question_generation_model(self, tenant_id: int, model_id: str) -> str:
        """Require an explicit question model to be active and tenant-visible."""
        model_id = model_id.strip()
        if not model_id:
            return ""
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception as exc:
            raise InvalidQuestionGenerationModelError(
                "question model must be an active chat model in this workspace"
            ) from exc
        if (
            model is None
            or model.get("status") != "active"
            or model.get("type") != "KnowledgeQA"
        ):
            raise InvalidQuestionGenerationModelError(
                "question model must be an active chat model in this workspace"
            )
        return model_id

    def get_asr_model(self, tenant_id: int, model_id: str) -> Transcriber:
        """Build the ASR client for a model visible to the given tenant.

        Go's ``GetASRModel`` does not gate construction on model type or status;
        the repository tenant scope and the ASR constructor define this path.
        """
        if model_id == "":
            raise ValueError("model ID cannot be empty")

        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load ASR model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise

        if model is None:
            logger.error(
                "ASR model not found model_id=%s tenant_id=%s", model_id, tenant_id
            )
            raise ModelNotFoundError()

        config = config_from_model(model)
        if config is None:
            raise ModelNotFoundError()
        logger.info("initializing ASR model name=%s source=%s", config.model_name, config.source)
        try:
            transcriber = self._transcriber_factory(config)
            if self._model_governance_repository is not None:
                transcriber = GovernedASR(
                    transcriber,
                    self._model_governance_repository,
                    tenant_id,
                    model,
                )
            return transcriber
        except Exception:
            logger.exception(
                "failed to initialize ASR model model_id=%s name=%s",
                config.model_id,
                config.model_name,
            )
            raise

    def resolve_embedding_identity(
        self, tenant_id: int, model_id: str
    ) -> EmbeddingModelIdentity:
        """Return Go's comparable name, endpoint, and configured dimension key."""
        model = self._get_active_model(tenant_id, model_id)
        parameters = _model_parameters(model)
        embedding = parameters.get("embedding_parameters") or {}
        if not isinstance(embedding, Mapping):
            raise ValueError("embedding parameters must be an object")
        dimension = _model_integer(embedding.get("dimension", 0), "embedding dimension")
        name = _model_string(model.get("name"), "model name")
        base_url = _model_string(parameters.get("base_url"), "model base_url")
        return EmbeddingModelIdentity(
            f"{name}|{base_url}|{dimension}", dimension
        )

    def get_embedding_model(self, tenant_id: int, model_id: str):
        """Build the active tenant-visible embedder used by search queries."""
        model = self._get_active_model(tenant_id, model_id)
        parameters = _model_parameters(model)
        app_id = _model_string(parameters.get("app_id"), "model app_id")
        app_secret = _model_string(parameters.get("app_secret"), "model app_secret")
        if app_secret:
            app_secret = self._secret_decryptor(app_secret)
        provider = str(parameters.get("provider") or "").strip().casefold()
        if (
            provider in {"weknoracloud", "weknora-cloud"}
            and (not app_id or not app_secret)
            and self._cloud_credentials_resolver is not None
        ):
            credentials = self._cloud_credentials_resolver(tenant_id, parameters)
            if credentials is not None:
                app_id = app_id or credentials[0]
                app_secret = app_secret or credentials[1]

        config = embedding_config_from_model(model, app_id, app_secret)
        logger.info(
            "initializing embedding model model_id=%s tenant_id=%s source=%s",
            model_id,
            tenant_id,
            config.source,
        )
        factory = self._embedding_factory or self._create_embedding_model
        try:
            embedder = factory(config)
            if self._model_governance_repository is not None:
                embedder = GovernedEmbedder(
                    embedder,
                    self._model_governance_repository,
                    tenant_id,
                    model,
                )
            return embedder
        except Exception:
            logger.exception(
                "failed to initialize embedding model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise

    def get_embedding_model_for_tenant(self, tenant_id: int, model_id: str):
        """Resolve a shared KB's embedding model under its owning tenant."""
        return self.get_embedding_model(tenant_id, model_id)

    def _get_active_model(self, tenant_id: int, model_id: str) -> Mapping[str, Any]:
        if not model_id:
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load embedding model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            raise ModelNotFoundError()
        if model.get("status") != "active":
            raise ValueError("model is not active")
        return model

    def _create_embedding_model(self, config: EmbeddingConfig):
        if config.source.casefold() == "local":
            return create_local_ollama_embedder(
                config, service=self._ollama_service
            )
        return create_remote_embedder(config)

    def get_vlm_model(self, tenant_id: int, model_id: str):
        """Build a vision model from the tenant-visible model row."""
        if model_id == "":
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load VLM model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            logger.error("VLM model not found model_id=%s tenant_id=%s", model_id, tenant_id)
            raise ModelNotFoundError()

        parameters = model.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        extra = parameters.get("extra_config") or {}
        headers = parameters.get("custom_headers") or {}
        if not isinstance(extra, Mapping) or not isinstance(headers, Mapping):
            raise ValueError("VLM model extra_config and custom_headers must be objects")
        source = model.get("source", "")
        interface_type = parameters.get("interface_type", "")
        if not interface_type:
            interface_type = "ollama" if source == "local" else "openai"
        try:
            max_concurrency = int(parameters.get("max_concurrency", 0) or 0)
        except (ValueError, TypeError) as exc:
            raise ValueError("model max_concurrency must be an integer") from exc
        app_id = parameters.get("app_id", "")
        app_secret = parameters.get("app_secret", "")
        if app_secret:
            app_secret = self._secret_decryptor(app_secret)
        if (
            parameters.get("provider", "").lower() in {"weknoracloud", "weknora-cloud"}
            and (not app_id or not app_secret)
            and self._cloud_credentials_resolver is not None
        ):
            credentials = self._cloud_credentials_resolver(tenant_id, parameters)
            if credentials is not None:
                app_id = app_id or credentials[0]
                app_secret = app_secret or credentials[1]
        config = VLMConfig(
            source=source,
            base_url=parameters.get("base_url", ""),
            model_name=model.get("name", ""),
            api_key=parameters.get("api_key", ""),
            model_id=model.get("id", model_id),
            interface_type=interface_type,
            provider=parameters.get("provider", ""),
            max_concurrency=max_concurrency,
            extra=dict(extra),
            custom_headers=dict(headers),
            override=parameters.get("spec"),
            app_id=app_id,
            app_secret=app_secret,
        )
        logger.info("initializing VLM model name=%s source=%s", config.model_name, config.source)
        try:
            model_client = self._vlm_factory(config)
            if self._model_governance_repository is not None:
                model_client = GovernedVLM(
                    model_client,
                    self._model_governance_repository,
                    tenant_id,
                    model,
                )
            return model_client
        except Exception:
            logger.exception(
                "failed to initialize VLM model model_id=%s name=%s",
                model_id,
                config.model_name,
            )
            raise

    def get_tool_image_describer(self, tenant_id: int, model_id: str) -> ToolImageDescriber:
        """Resolve a tenant VLM as the Agent round runner's image fallback."""
        return adapt_vlm_tool_image_describer(self.get_vlm_model(tenant_id, model_id))

    def get_rerank_model(self, tenant_id: int, model_id: str):
        """Build a reranker from the active model row visible to this tenant.

        This mirrors Go's ``GetRerankModel`` boundary: the service validates
        the tenant-scoped active row and resolves workspace cloud credentials;
        the runtime owns protocol selection and client construction.
        """
        if not model_id:
            raise ValueError("model ID cannot be empty")
        try:
            model = self._repository.get_by_id(tenant_id, model_id)
        except Exception:
            logger.exception(
                "failed to load rerank model model_id=%s tenant_id=%s",
                model_id,
                tenant_id,
            )
            raise
        if model is None:
            logger.error(
                "rerank model not found model_id=%s tenant_id=%s", model_id, tenant_id
            )
            raise ModelNotFoundError()
        if model.get("status") != "active":
            raise ValueError(f"rerank model {model_id!r} is not active")

        parameters = model.get("parameters") or {}
        if not isinstance(parameters, Mapping):
            raise ValueError("model parameters must be an object")
        extra = parameters.get("extra_config") or {}
        headers = parameters.get("custom_headers") or {}
        spec = parameters.get("spec")
        if not isinstance(extra, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in extra.items()
        ):
            raise ValueError("rerank model extra_config must contain string values")
        if not isinstance(headers, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in headers.items()
        ):
            raise ValueError("rerank model custom_headers must contain string values")
        if spec is not None and not isinstance(spec, Mapping):
            raise ValueError("rerank model spec must be an object")

        def string_field(value: Any, field_name: str) -> str:
            if value is None:
                return ""
            if not isinstance(value, str):
                raise ValueError(f"rerank model {field_name} must be a string")
            return value

        provider = string_field(parameters.get("provider"), "provider")
        app_id = string_field(parameters.get("app_id"), "app_id")
        app_secret = string_field(parameters.get("app_secret"), "app_secret")
        if app_secret:
            app_secret = self._secret_decryptor(app_secret)
        if (
            isinstance(provider, str)
            and provider.strip().casefold() in {"weknoracloud", "weknora-cloud"}
            and (not app_id or not app_secret)
            and self._cloud_credentials_resolver is not None
        ):
            credentials = self._cloud_credentials_resolver(tenant_id, parameters)
            if credentials is not None:
                app_id = app_id or credentials[0]
                app_secret = app_secret or credentials[1]

        config = RerankConfig(
            source=string_field(model.get("source"), "source"),
            base_url=string_field(parameters.get("base_url"), "base_url"),
            model_name=string_field(model.get("name"), "name"),
            api_key=string_field(parameters.get("api_key"), "api_key"),
            model_id=string_field(model.get("id"), "id") or model_id,
            provider=provider,
            spec=spec,
            extra_config=dict(extra),
            custom_headers=dict(headers),
            app_id=app_id,
            app_secret=app_secret,
        )
        logger.info(
            "initializing rerank model model_id=%s name=%s source=%s",
            config.model_id,
            config.model_name,
            config.source,
        )
        try:
            reranker = self._reranker_factory(config)
            if self._model_governance_repository is not None:
                reranker = GovernedReranker(
                    reranker,
                    self._model_governance_repository,
                    tenant_id,
                    model,
                )
            return reranker
        except Exception:
            logger.exception(
                "failed to initialize rerank model model_id=%s name=%s",
                model_id,
                config.model_name,
            )
            raise


def _format_model_in_use_message(kb_count: int, agent_count: int, memory: bool) -> str:
    parts = []
    if kb_count > 0:
        parts.append(f"{kb_count} knowledge base(s)")
    if agent_count > 0:
        parts.append(f"{agent_count} agent(s)")
    if memory:
        parts.append("long-term memory")
    return (
        "model is used by "
        + " and ".join(parts)
        + "; reconfigure or remove those references before deleting"
    )
