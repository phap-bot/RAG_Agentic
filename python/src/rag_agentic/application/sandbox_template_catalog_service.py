"""Application orchestration for sandbox provider template catalogs.

Ports ``TenantSandboxConfigService.QueryTemplates``. Concrete provider SDKs
implement the small catalog protocol; this service owns validation, rebuild
ordering, persistence and retirement of superseded template IDs.
"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
import logging
from threading import Lock
from typing import Protocol

from rag_agentic.application.repository.tenant_sandbox_config import (
    TenantSandboxConfigRepository,
)
from rag_agentic.application.tenant_sandbox_config_service import (
    DOCKER_DISABLED_MESSAGE,
    DockerSandboxDisabledError,
    SandboxConfigBadRequestError,
    SandboxConfigNotFoundError,
)
from rag_agentic.sandbox.config_merge import (
    SandboxConfigMergeError,
    merge_sandbox_config_for_update,
)
from rag_agentic.sandbox.effective_config import (
    EffectiveSandboxConfig,
    check_private_endpoint_policy,
    default_config,
    docker_backend_enabled,
    resolve_effective_config,
)
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    validate_outbound_url,
)
from rag_agentic.sandbox.template_catalog import (
    DEFAULT_DOCKER_IMAGE,
    RemoteTemplate,
    deduplicate_templates,
    ensure_template_key,
    hide_superseded_templates,
    is_template_build_failed,
    is_template_ready,
    pick_desktop_template,
    pick_standard_template,
    sandbox_identity,
    sort_templates,
    template_ids,
)
from rag_agentic.sandbox.tenant_config import (
    SANDBOX_WORKSPACE_POLICY_CONFIG_NAME,
    CubeSandboxConfig,
    DockerSandboxConfig,
    E2BSandboxConfig,
    TenantSandboxConfig,
)


logger = logging.getLogger(__name__)


class RemoteTemplateCatalog(Protocol):
    def list_templates(self) -> list[RemoteTemplate]: ...

    def ensure_standard_template(self) -> RemoteTemplate | None: ...

    def replace_standard_template(self) -> RemoteTemplate | None: ...

    def delete_superseded_standard_templates(self, keep_id: str) -> None: ...


@dataclass(frozen=True, slots=True)
class QuerySandboxTemplatesInput:
    config: TenantSandboxConfig | None = None
    config_id: str = ""
    ensure_standard: bool = False
    replace_standard: bool = False
    ensure_desktop: bool = False
    replace_desktop: bool = False


@dataclass(slots=True)
class SandboxTemplateCatalogResult:
    templates: list[RemoteTemplate] = field(default_factory=list)
    standard_template_id: str = ""
    desktop_template_id: str = ""
    provisioned: bool = False


class _Singleflight:
    """Share one concurrent ensure/rebuild result for a provider cluster key."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pending: dict[str, Future[RemoteTemplate | None]] = {}

    def do(self, key: str, operation: Callable[[], RemoteTemplate | None]) -> RemoteTemplate | None:
        with self._lock:
            future = self._pending.get(key)
            owner = future is None
            if future is None:
                future = Future()
                self._pending[key] = future
        if not owner:
            return future.result()
        try:
            result = operation()
            future.set_result(result)
            return result
        except BaseException as exc:
            future.set_exception(exc)
            raise
        finally:
            with self._lock:
                if self._pending.get(key) is future:
                    del self._pending[key]


class SandboxTemplateCatalogService:
    def __init__(
        self,
        repository: TenantSandboxConfigRepository,
        catalog_factory: Callable[[EffectiveSandboxConfig], RemoteTemplateCatalog],
        *,
        docker_enabled: Callable[[], bool] = docker_backend_enabled,
        replace_guard: Callable[[int, TenantSandboxConfig], None] | None = None,
        desktop_catalog_supported: Callable[[RemoteTemplateCatalog], bool] | None = None,
    ) -> None:
        self._repository = repository
        self._catalog_factory = catalog_factory
        self._docker_enabled = docker_enabled
        self._replace_guard = replace_guard
        self._desktop_catalog_supported = desktop_catalog_supported or (
            lambda catalog: all(
                callable(getattr(catalog, name, None))
                for name in (
                    "ensure_desktop_template",
                    "replace_desktop_template",
                    "delete_superseded_desktop_templates",
                )
            )
        )
        self._singleflight = _Singleflight()

    def query(
        self, tenant_id: int, request: QuerySandboxTemplatesInput
    ) -> SandboxTemplateCatalogResult:
        if request.replace_standard and not request.config_id.strip():
            raise SandboxConfigBadRequestError("config_id is required to rebuild the standard template")
        if request.replace_desktop and not request.config_id.strip():
            raise SandboxConfigBadRequestError("config_id is required to rebuild the desktop template")

        existing: TenantSandboxConfig | None = None
        if request.config_id.strip():
            entity = self._repository.get_by_id(tenant_id, request.config_id.strip())
            if entity is None or entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME:
                raise SandboxConfigNotFoundError("sandbox config not found")
            existing = (
                TenantSandboxConfig.from_json_dict(entity.config)
                if entity.config is not None
                else None
            )

        incoming = request.config
        if incoming is None:
            merged, existing = existing, None
        else:
            try:
                merged = merge_sandbox_config_for_update(incoming, existing)
            except SandboxConfigMergeError as exc:
                raise SandboxConfigBadRequestError(str(exc)) from exc
        if merged is None:
            raise SandboxConfigBadRequestError("sandbox config is required")
        if request.replace_standard or request.replace_desktop:
            if self._replace_guard is not None:
                self._replace_guard(tenant_id, merged)

        self._prepare_for_catalog(merged)
        check_private_endpoint_policy(merged)
        policy = OutboundURLPolicy(allow_private=merged.allow_private_endpoints)
        for endpoint in _config_endpoints(merged):
            validate_outbound_url(endpoint, policy)
        effective = resolve_effective_config(merged, default_config())
        catalog = self._catalog_factory(effective)
        templates = deduplicate_templates(catalog.list_templates())
        result = SandboxTemplateCatalogResult(templates=templates)

        standard = pick_standard_template(templates)
        if standard is not None:
            result.standard_template_id = standard.id
        old_standard_ids = template_ids(templates)
        want_standard = request.replace_standard or (
            request.ensure_standard and standard is None
        )
        if want_standard:
            operation = "replace" if request.replace_standard else "ensure"
            method = (
                catalog.replace_standard_template
                if request.replace_standard
                else catalog.ensure_standard_template
            )
            rebuilt = self._singleflight.do(
                f"{operation}:{ensure_template_key(tenant_id, merged)}", method
            )
            if rebuilt is None:
                raise RuntimeError("sandbox provider returned no standard template")
            result.templates = deduplicate_templates([*result.templates, rebuilt])
            if is_template_ready(rebuilt.status):
                result.provisioned = True
                if request.replace_standard:
                    if self._persist_spawn_template_id(
                        tenant_id, merged, rebuilt.id, old_standard_ids
                    ):
                        result.standard_template_id = rebuilt.id
                        result.templates = hide_superseded_templates(
                            result.templates, rebuilt.id
                        )
                        try:
                            catalog.delete_superseded_standard_templates(rebuilt.id)
                        except Exception:
                            logger.warning("delete superseded standard templates failed", exc_info=True)
                else:
                    result.standard_template_id = rebuilt.id
            elif not is_template_build_failed(rebuilt.status):
                result.provisioned = True
                if not result.standard_template_id:
                    result.standard_template_id = rebuilt.id

        desktop = pick_desktop_template(result.templates)
        if desktop is not None:
            result.desktop_template_id = desktop.id
        old_desktop_ids = template_ids(result.templates, desktop=True)
        want_desktop = request.replace_desktop or (
            request.ensure_desktop and desktop is None
        )
        if want_desktop:
            if not self._desktop_catalog_supported(catalog):
                if request.replace_desktop:
                    raise RuntimeError("sandbox provider does not expose desktop templates")
            else:
                operation = "replace-desktop" if request.replace_desktop else "ensure-desktop"
                method_name = (
                    "replace_desktop_template"
                    if request.replace_desktop
                    else "ensure_desktop_template"
                )
                method = getattr(catalog, method_name)
                try:
                    rebuilt_desktop = self._singleflight.do(
                        f"{operation}:{ensure_template_key(tenant_id, merged)}", method
                    )
                except Exception:
                    if request.replace_desktop:
                        raise
                    logger.warning("ensure desktop template failed", exc_info=True)
                    rebuilt_desktop = None
                if rebuilt_desktop is None:
                    if request.replace_desktop:
                        raise RuntimeError("sandbox provider returned no desktop template")
                else:
                    result.templates = deduplicate_templates(
                        [*result.templates, rebuilt_desktop]
                    )
                    if is_template_ready(rebuilt_desktop.status):
                        result.provisioned = True
                        if request.replace_desktop:
                            if self._persist_spawn_template_id(
                                tenant_id, merged, rebuilt_desktop.id, old_desktop_ids
                            ):
                                result.desktop_template_id = rebuilt_desktop.id
                                result.templates = hide_superseded_templates(
                                    result.templates,
                                    rebuilt_desktop.id,
                                    desktop=True,
                                )
                                try:
                                    catalog.delete_superseded_desktop_templates(
                                        rebuilt_desktop.id
                                    )
                                except Exception:
                                    logger.warning(
                                        "delete superseded desktop templates failed",
                                        exc_info=True,
                                    )
                        else:
                            result.desktop_template_id = rebuilt_desktop.id
                    elif not is_template_build_failed(rebuilt_desktop.status):
                        result.provisioned = True
                        if not result.desktop_template_id:
                            result.desktop_template_id = rebuilt_desktop.id

        result.templates = sort_templates(result.templates)
        return result

    def _prepare_for_catalog(self, config: TenantSandboxConfig) -> None:
        if config.sandbox_type == "cube":
            if config.cube is None:
                config.cube = CubeSandboxConfig()
            if not config.cube.template_id.strip():
                config.cube.template_id = "__catalog__"
        elif config.sandbox_type == "e2b":
            if config.e2b is None:
                config.e2b = E2BSandboxConfig()
            if not config.e2b.template_id.strip():
                config.e2b.template_id = "__catalog__"
        elif config.sandbox_type == "docker":
            if not self._docker_enabled():
                raise DockerSandboxDisabledError(DOCKER_DISABLED_MESSAGE)

            if config.docker is None:
                config.docker = DockerSandboxConfig()
            if not config.docker.image.strip():
                config.docker.image = DEFAULT_DOCKER_IMAGE
        else:
            raise SandboxConfigBadRequestError(
                "sandbox template catalog only supports cube, e2b and docker backends"
            )

    def _persist_spawn_template_id(
        self,
        tenant_id: int,
        merged: TenantSandboxConfig,
        new_id: str,
        old_ids: list[str],
    ) -> bool:
        new_id = new_id.strip()
        if not new_id:
            return False
        identity = sandbox_identity(merged)
        old = {value.strip() for value in old_ids if value.strip()}
        succeeded = True
        try:
            entities = self._repository.list_by_tenant(tenant_id)
        except Exception:
            logger.warning("list configs for template persistence failed", exc_info=True)
            return False
        for entity in entities:
            if entity.name == SANDBOX_WORKSPACE_POLICY_CONFIG_NAME or entity.config is None:
                continue
            config = TenantSandboxConfig.from_json_dict(entity.config)
            if sandbox_identity(config) != identity:
                continue
            current = _spawn_template_id(config)
            if current == new_id or (current and current not in old):
                continue
            previous = current
            if not _set_spawn_template_id(config, new_id):
                continue
            entity.config = config.to_json_dict()
            try:
                self._repository.update(entity)
            except Exception:
                _set_spawn_template_id(config, previous)
                entity.config = config.to_json_dict()
                logger.warning(
                    "persist rebuilt template id on config %s failed", entity.id, exc_info=True
                )
                succeeded = False
        return succeeded


def _config_endpoints(config: TenantSandboxConfig) -> list[str]:
    values: list[str] = []
    if config.cube is not None:
        values.extend(
            value for value in (config.cube.api_url, config.cube.proxy_url) if value
        )
    if config.e2b is not None:
        if config.e2b.api_url:
            values.append(config.e2b.api_url)
    return values


def _spawn_template_id(config: TenantSandboxConfig) -> str:
    if config.sandbox_type == "cube" and config.cube is not None:
        return config.cube.template_id.strip()
    if config.sandbox_type == "e2b" and config.e2b is not None:
        return config.e2b.template_id.strip()
    if config.sandbox_type == "docker" and config.docker is not None:
        return config.docker.image.strip()
    return ""


def _set_spawn_template_id(config: TenantSandboxConfig, template_id: str) -> bool:
    if config.sandbox_type == "cube" and config.cube is not None:
        config.cube.template_id = template_id
        return True
    if config.sandbox_type == "e2b" and config.e2b is not None:
        config.e2b.template_id = template_id
        return True
    return False


__all__ = [
    "QuerySandboxTemplatesInput",
    "RemoteTemplateCatalog",
    "SandboxTemplateCatalogResult",
    "SandboxTemplateCatalogService",
]
