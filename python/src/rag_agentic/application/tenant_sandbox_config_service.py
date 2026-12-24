"""Sanitize tenant sandbox settings before persistence.

Ported from ``internal/application/service/tenant_sandbox_config.go``. The
service function is pure apart from explicitly supplied deployment gates and
the default AES/environment providers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.application.repository.tenant_sandbox_config import (
    TenantSandboxConfigEntity,
    TenantSandboxConfigRepository,
    get_system_aes_key,
)
from rag_agentic.sandbox.allocation import (
    AllocationModeError,
    Mode,
    USER_MODE_ENV_VAR,
    parse_mode,
    user_mode_available,
    validate_retention_days,
)
from rag_agentic.sandbox.config_merge import (
    SandboxConfigMergeError,
    merge_sandbox_config_for_update,
)
from rag_agentic.sandbox.config_validation import (
    SandboxConfigValidationError,
    parse_sandbox_type,
    normalize_cube_dns_servers,
)
from rag_agentic.sandbox.effective_config import (
    DOCKER_BACKEND_ENABLED_ENV,
    check_private_endpoint_policy,
    default_config,
    docker_backend_enabled,
    resolve_effective_config,
)
from rag_agentic.sandbox.network_policy import (
    SandboxNetworkPolicyValidationError,
    validate_sandbox_network_policy,
)
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    validate_outbound_url,
)
from rag_agentic.sandbox.tenant_config import (
    SANDBOX_ALLOCATION_USER,
    SKILL_ROLLOUT_NEW_SESSION,
    SKILL_ROLLOUT_NEXT_TURN,
    TenantSandboxConfig,
    SANDBOX_WORKSPACE_POLICY_CONFIG_NAME,
)


class SandboxConfigBadRequestError(ValueError):
    """A tenant sandbox config is syntactically valid JSON but not acceptable."""


class DockerSandboxDisabledError(SandboxConfigValidationError):
    """Docker backend is unavailable until a deployment administrator enables it."""


DOCKER_DISABLED_MESSAGE = (
    "sandbox: docker backend is disabled; enable it in System Settings or set "
    f"{DOCKER_BACKEND_ENABLED_ENV}=true"
)
_DOCKER_DISABLED_MESSAGE = DOCKER_DISABLED_MESSAGE
_SESSION_METADATA_KEY = "weknora_session_id"
_ALLOCATION_METADATA_KEY = "weknora_allocation"
_USER_ALLOCATION_VALUE = "user"
logger = logging.getLogger(__name__)


class SandboxConfigNameRequiredError(ValueError):
    """A create request omitted its required display name."""


class SandboxConfigNotFoundError(LookupError):
    """A sandbox config does not exist in the requested tenant."""


class NamedSandboxBackendUnsupportedError(ValueError):
    """Named configs support only provider backends that can be persisted."""


@dataclass(frozen=True, slots=True)
class CreateSandboxConfigInput:
    name: str
    description: str = ""
    config: TenantSandboxConfig | None = None


@dataclass(frozen=True, slots=True)
class UpdateSandboxConfigInput:
    name: str = ""
    description: str = ""
    config: TenantSandboxConfig | None = None


@dataclass(frozen=True, slots=True)
class SandboxInventory:
    sandbox_count: int = 0
    session_ids: tuple[str, ...] = ()
    agent_names: tuple[str, ...] = ()
    user_sandbox_count: int = 0
    unverifiable: bool = False


class SandboxConfigCreateBarrier(Protocol):
    """Admission barrier held while a config is being removed."""

    def check(self) -> None: ...

    def release(self) -> None: ...

    def seal(self) -> None: ...


class SandboxesStillLiveError(RuntimeError):
    def __init__(self, inventory: SandboxInventory) -> None:
        super().__init__("sandbox config still owns live sandboxes")
        self.inventory = inventory


class SandboxInventoryUnverifiableError(RuntimeError):
    """The provider inventory failed; force is required to remove the config."""


class SandboxSnapshotReleaseFailedError(RuntimeError):
    """One or more provider skill snapshots could not be released."""


class TenantSandboxConfigService:
    """Tenant-scoped CRUD orchestration for named sandbox configurations."""

    def __init__(
        self,
        repository: TenantSandboxConfigRepository,
        *,
        aes_key_provider: Callable[[], bytes | None] = get_system_aes_key,
        docker_enabled: Callable[[], bool] = docker_backend_enabled,
        user_allocation_available: Callable[[], bool] = user_mode_available,
        sandbox_inventory_loader: Callable[
            [int, str, TenantSandboxConfig | None], Sequence[Mapping[str, str]]
        ]
        | None = None,
        agent_names_loader: Callable[[int, str], Sequence[str]] | None = None,
        create_barrier_factory: Callable[[int, str], SandboxConfigCreateBarrier]
        | None = None,
        snapshot_release: Callable[[int, str, TenantSandboxConfigEntity, bool], None]
        | None = None,
        allocation_repository: Any | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._repository = repository
        self._aes_key_provider = aes_key_provider
        self._docker_enabled = docker_enabled
        self._user_allocation_available = user_allocation_available
        self._sandbox_inventory_loader = sandbox_inventory_loader
        self._agent_names_loader = agent_names_loader
        self._create_barrier_factory = create_barrier_factory
        self._snapshot_release = snapshot_release
        self._allocation_repository = allocation_repository
        self._now = now

    def create(
        self, tenant_id: int, payload: CreateSandboxConfigInput
    ) -> TenantSandboxConfigEntity:
        _validate_named_backend(payload.config, self._docker_enabled)
        merged = self._sanitize(payload.config, None)
        name = payload.name.strip()
        if not name:
            raise SandboxConfigNameRequiredError("sandbox config name is required")
        entity = TenantSandboxConfigEntity(
            id=str(uuid4()),
            tenant_id=tenant_id,
            name=name,
            description=payload.description,
            sandbox_type=merged.sandbox_type if merged is not None else "",
            config=merged.to_json_dict() if merged is not None else None,
        )
        self._repository.create(entity)
        return entity

    def list(self, tenant_id: int) -> list[TenantSandboxConfigEntity]:
        return [
            entity
            for entity in self._repository.list_by_tenant(tenant_id)
            if entity.name != SANDBOX_WORKSPACE_POLICY_CONFIG_NAME
        ]

    def get(self, tenant_id: int, config_id: str) -> TenantSandboxConfigEntity | None:
        entity = self._repository.get_by_id(tenant_id, config_id)
        if entity is not None and entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME:
            return None
        return entity

    def workspace_scripts_disabled(self, tenant_id: int) -> bool:
        return any(
            entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME
            for entity in self._repository.list_by_tenant(tenant_id)
        )

    def set_workspace_scripts_disabled(self, tenant_id: int, disabled: bool) -> None:
        policy = next(
            (
                entity
                for entity in self._repository.list_by_tenant(tenant_id)
                if entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME
            ),
            None,
        )
        if disabled:
            if policy is not None:
                return
            config = TenantSandboxConfig(sandbox_type="disabled")
            self._repository.create(
                TenantSandboxConfigEntity(
                    id=str(uuid4()),
                    tenant_id=tenant_id,
                    name=SANDBOX_WORKSPACE_POLICY_CONFIG_NAME,
                    sandbox_type="disabled",
                    config=config.to_json_dict(),
                )
            )
            return
        if policy is not None:
            self._repository.soft_delete(tenant_id, policy.id)

    def inventory(self, tenant_id: int, config_id: str) -> SandboxInventory:
        entity = self._repository.get_by_id(tenant_id, config_id)
        if entity is None:
            raise SandboxConfigNotFoundError("sandbox config not found")
        if entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME:
            raise SandboxConfigBadRequestError("workspace policy has no sandbox inventory")

        summaries: Sequence[Mapping[str, str]] = ()
        unverifiable = self._sandbox_inventory_loader is None
        if self._sandbox_inventory_loader is not None:
            try:
                config = (
                    TenantSandboxConfig.from_json_dict(entity.config)
                    if entity.config is not None
                    else None
                )
                summaries = self._sandbox_inventory_loader(tenant_id, config_id, config)
            except Exception:
                logger.warning(
                    "sandbox inventory of config %s is unverifiable", config_id, exc_info=True
                )
                unverifiable = True

        session_ids = tuple(
            session_id
            for summary in summaries
            if (session_id := summary.get(_SESSION_METADATA_KEY, ""))
        )
        user_sandbox_count = sum(
            summary.get(_ALLOCATION_METADATA_KEY, "") == _USER_ALLOCATION_VALUE
            for summary in summaries
        )
        agent_names: tuple[str, ...] = ()
        if self._agent_names_loader is not None:
            try:
                agent_names = tuple(self._agent_names_loader(tenant_id, config_id))
            except Exception:
                logger.warning("failed to list agents for sandbox config %s", config_id, exc_info=True)
        return SandboxInventory(
            sandbox_count=len(summaries),
            session_ids=session_ids,
            agent_names=agent_names,
            user_sandbox_count=user_sandbox_count,
            unverifiable=unverifiable,
        )

    def delete(self, tenant_id: int, config_id: str, *, force: bool = False) -> None:
        entity = self._repository.get_by_id(tenant_id, config_id)
        if entity is None:
            raise SandboxConfigNotFoundError("sandbox config not found")
        if entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME:
            raise SandboxConfigBadRequestError("workspace policy cannot be deleted here")

        cordon_at = self._now()
        self._repository.set_cordon(tenant_id, config_id, cordon_at)
        barrier: SandboxConfigCreateBarrier | None = None
        deleted = False
        try:
            if self._create_barrier_factory is not None:
                barrier = self._create_barrier_factory(tenant_id, config_id)
            cordon_at = self._keep_delete_cordon(tenant_id, config_id, cordon_at)
            inventory = self.inventory(tenant_id, config_id)
            if inventory.unverifiable and not force:
                raise SandboxInventoryUnverifiableError(
                    "cannot verify whether the sandbox config still owns sandboxes"
                )
            if inventory.sandbox_count > 0:
                raise SandboxesStillLiveError(inventory)

            cordon_at = self._keep_delete_cordon(tenant_id, config_id, cordon_at)
            if self._snapshot_release is not None:
                try:
                    self._snapshot_release(tenant_id, config_id, entity, force)
                except Exception as exc:
                    if not force:
                        raise SandboxSnapshotReleaseFailedError(
                            f"failed to release skill snapshots: {exc}"
                        ) from exc
                    logger.warning(
                        "force deleting sandbox config %s after snapshot release failed",
                        config_id,
                        exc_info=True,
                    )
            if barrier is not None:
                barrier.check()
            cordon_at = self._keep_delete_cordon(tenant_id, config_id, cordon_at)
            self._repository.delete_with_user_machines(
                tenant_id, config_id, self._allocation_repository
            )
            deleted = True
            if barrier is not None:
                barrier.seal()
        except Exception:
            if barrier is not None:
                barrier.release()
            raise
        finally:
            if not deleted:
                self._repository.clear_cordon_if(tenant_id, config_id, cordon_at)

    def _keep_delete_cordon(
        self, tenant_id: int, config_id: str, cordon_at: datetime
    ) -> datetime:
        now = self._now()
        if now - cordon_at < timedelta(minutes=1):
            return cordon_at
        self._repository.refresh_cordon(tenant_id, config_id, cordon_at, now)
        return now

    def update(
        self, tenant_id: int, config_id: str, payload: UpdateSandboxConfigInput
    ) -> TenantSandboxConfigEntity | None:
        entity = self._repository.get_by_id(tenant_id, config_id)
        if entity is None:
            return None
        if entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME:
            raise SandboxConfigBadRequestError("workspace policy cannot be edited here")
        incoming = payload.config
        if incoming is not None and incoming.sandbox_type.strip():
            _validate_named_backend(incoming, self._docker_enabled)
        existing = (
            TenantSandboxConfig.from_json_dict(entity.config)
            if entity.config is not None
            else None
        )
        merged = self._sanitize(incoming, existing)
        _validate_named_backend(merged, self._docker_enabled)
        name = payload.name.strip()
        if name:
            entity.name = name
        entity.description = payload.description
        entity.config = merged.to_json_dict() if merged is not None else None
        if merged is not None:
            entity.sandbox_type = merged.sandbox_type
        self._repository.update(entity)
        return entity

    def _sanitize(
        self,
        incoming: TenantSandboxConfig | None,
        existing: TenantSandboxConfig | None,
    ) -> TenantSandboxConfig | None:
        return sanitize_sandbox_config(
            incoming,
            existing,
            aes_key_provider=self._aes_key_provider,
            docker_enabled=self._docker_enabled,
            user_allocation_available=self._user_allocation_available,
        )


def _validate_named_backend(
    config: TenantSandboxConfig | None, docker_enabled: Callable[[], bool]
) -> None:
    if config is None or not config.sandbox_type.strip():
        raise SandboxConfigBadRequestError("sandbox backend type is required")
    try:
        backend = parse_sandbox_type(config.sandbox_type)
    except SandboxConfigValidationError as exc:
        raise NamedSandboxBackendUnsupportedError(
            "named sandbox configs only support cube, e2b and docker backends"
        ) from exc
    if backend.value not in {"cube", "e2b", "docker"}:
        raise NamedSandboxBackendUnsupportedError(
            "named sandbox configs only support cube, e2b and docker backends"
        )
    if backend.value == "docker" and not docker_enabled():
        raise DockerSandboxDisabledError(_DOCKER_DISABLED_MESSAGE)


def sanitize_sandbox_config(
    incoming: TenantSandboxConfig | None,
    existing: TenantSandboxConfig | None,
    *,
    aes_key_provider: Callable[[], bytes | None] = get_system_aes_key,
    docker_enabled: Callable[[], bool] = docker_backend_enabled,
    user_allocation_available: Callable[[], bool] = user_mode_available,
) -> TenantSandboxConfig | None:
    """Merge redacted secrets and reject settings the runtime cannot honor."""
    if incoming is None:
        return None
    check_private_endpoint_policy(incoming)
    try:
        merged = merge_sandbox_config_for_update(incoming, existing)
    except SandboxConfigMergeError as exc:
        raise SandboxConfigBadRequestError(str(exc)) from exc
    if merged is None:
        return None

    if merged.sandbox_type:
        backend = parse_sandbox_type(merged.sandbox_type)
        if backend.value == "docker" and not docker_enabled():
            raise DockerSandboxDisabledError(_DOCKER_DISABLED_MESSAGE)

    if merged.cube is not None:
        try:
            merged.cube.dns_servers = normalize_cube_dns_servers(merged.cube.dns_servers)
        except SandboxConfigValidationError as exc:
            raise SandboxConfigBadRequestError(str(exc)) from exc

    try:
        validate_sandbox_network_policy(merged)
    except SandboxNetworkPolicyValidationError as exc:
        raise SandboxConfigBadRequestError(str(exc)) from exc

    policy = OutboundURLPolicy(allow_private=merged.allow_private_endpoints)
    for endpoint in _sandbox_config_endpoints(merged):
        validate_outbound_url(endpoint, policy)

    if _sandbox_config_has_secrets(merged) and aes_key_provider() is None:
        raise SandboxConfigBadRequestError(
            "SYSTEM_AES_KEY is not configured; refusing to store sandbox credentials in plaintext"
        )

    # Resolution is the runtime's completeness and Docker endpoint check. Keep
    # this after the key preflight to preserve the Go service's error ordering.
    resolve_effective_config(merged, default_config())
    _validate_skill_rollout(merged.skill_rollout)
    _validate_allocation_policy(merged, existing, user_allocation_available)
    return merged


def _validate_skill_rollout(value: str) -> None:
    if value.strip() not in ("", SKILL_ROLLOUT_NEXT_TURN, SKILL_ROLLOUT_NEW_SESSION):
        raise SandboxConfigBadRequestError("invalid skill_rollout")


def _validate_allocation_policy(
    merged: TenantSandboxConfig,
    existing: TenantSandboxConfig | None,
    user_available: Callable[[], bool],
) -> None:
    try:
        mode = parse_mode(merged.allocation_mode)
    except AllocationModeError as exc:
        raise SandboxConfigBadRequestError("invalid allocation_mode") from exc
    already_user = (
        existing is not None
        and existing.allocation_mode.strip() == SANDBOX_ALLOCATION_USER
    )
    if mode is Mode.USER and not already_user and not user_available():
        raise SandboxConfigBadRequestError(
            "allocation_mode=user is not enabled on this deployment "
            f"(set {USER_MODE_ENV_VAR}=enabled on every replica; Redis is required)"
        )
    try:
        validate_retention_days(merged.user_sandbox_empty_retention_days)
    except ValueError as exc:
        raise SandboxConfigBadRequestError(str(exc)) from exc


def _sandbox_config_endpoints(config: TenantSandboxConfig) -> list[str]:
    endpoints: list[str] = []
    if config.cube is not None:
        endpoints.extend(
            value for value in (config.cube.api_url, config.cube.proxy_url) if value != ""
        )
    # Match Go: the early save check includes only E2B APIURL. ResolveEffectiveConfig
    # validates E2B ProxyURL later in the same service flow.
    if config.e2b is not None and config.e2b.api_url != "":
        endpoints.append(config.e2b.api_url)
    return endpoints


def _sandbox_config_has_secrets(config: TenantSandboxConfig) -> bool:
    if config.cube is not None and config.cube.api_key:
        return True
    if config.e2b is not None and config.e2b.api_key:
        return True
    if config.env_vars and any(config.env_vars.values()):
        return True
    if config.network is not None:
        if any(
            injection.secret
            for rule in config.network.cube_rules
            for injection in rule.inject
        ):
            return True
        if any(value for rule in config.network.e2b_host_rules for value in rule.headers.values()):
            return True
    return False


__all__ = [
    "CreateSandboxConfigInput",
    "DOCKER_DISABLED_MESSAGE",
    "DockerSandboxDisabledError",
    "NamedSandboxBackendUnsupportedError",
    "SandboxConfigNameRequiredError",
    "SandboxConfigBadRequestError",
    "SandboxConfigCreateBarrier",
    "SandboxConfigNotFoundError",
    "SandboxInventory",
    "SandboxInventoryUnverifiableError",
    "SandboxSnapshotReleaseFailedError",
    "SandboxesStillLiveError",
    "TenantSandboxConfigService",
    "UpdateSandboxConfigInput",
    "sanitize_sandbox_config",
]
