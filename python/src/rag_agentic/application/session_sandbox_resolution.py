"""Tenant and workspace policy for resolving explicit sandbox configs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from rag_agentic.application.repository.session_sandbox_pin import (
    SandboxPin,
    SessionSandboxPinner,
)


logger = logging.getLogger(__name__)
GLOBAL_DEFAULT_SANDBOX_CONFIG_ID = "-"
HOST_SKILL_TARGET_ID = "host"
NAMED_BACKEND_TYPES = frozenset({"cube", "e2b", "docker"})


class WorkspaceSandboxPolicy(Protocol):
    def workspace_scripts_disabled(self, context: Any, tenant_id: int) -> bool: ...


class TenantSandboxConfigResolver(Protocol):
    def resolve(self, context: Any, tenant_id: int, config_id: str) -> Any: ...


class DisabledSandboxManager:
    """Manager sentinel returned when the workspace has no active sandbox."""

    sandbox_type = "disabled"


@dataclass(frozen=True, slots=True)
class SandboxResolveOptions:
    lite_host_manager: Any = None
    lite_only: bool = False
    host_skill_installer: Any = None


class PinnedSessionSandboxResolver:
    """Implement the turn resolver protocol with persistent session pins."""

    def __init__(
        self,
        tenant_config_resolver: TenantSandboxConfigResolver | None,
        pinner: SessionSandboxPinner | None,
        *,
        fallback_manager: Any = None,
        policy: WorkspaceSandboxPolicy | None = None,
        options: SandboxResolveOptions | None = None,
    ) -> None:
        self._tenant_config_resolver = tenant_config_resolver
        self._pinner = pinner
        self._fallback_manager = fallback_manager
        self._policy = policy
        self._options = options or SandboxResolveOptions()

    def resolve_for_session(
        self, context: Any, tenant_id: int, session_id: str, config_id: str
    ) -> Any:
        manager, _ = resolve_sandbox_for_execution(
            context,
            self._tenant_config_resolver,
            self._fallback_manager,
            self._pinner,
            tenant_id,
            session_id,
            config_id,
            self._policy,
            self._options,
        )
        return manager


def workspace_scripts_disabled(
    context: Any, policy: WorkspaceSandboxPolicy | None, tenant_id: int
) -> bool:
    """Read the workspace kill switch; policy lookup errors fail open like Go."""
    if policy is None or tenant_id == 0:
        return False
    try:
        return bool(policy.workspace_scripts_disabled(context, tenant_id))
    except Exception:
        logger.warning(
            "failed to read workspace sandbox policy tenant_id=%s; continuing resolution",
            tenant_id,
            exc_info=True,
        )
        return False


def resolve_tenant_sandbox_for_config(
    context: Any,
    resolver: TenantSandboxConfigResolver | None,
    fallback_manager: Any,
    tenant_id: int,
    config_id: str,
    policy: WorkspaceSandboxPolicy | None = None,
) -> Any:
    """Resolve a named tenant config without substituting the process default.

    ``fallback_manager`` is accepted to mirror Go's call contract but is not
    used for named configs. Empty and deployment-default IDs produce a
    disabled manager; Lite host selection belongs to its separate execution
    resolver path.
    """
    del fallback_manager
    if workspace_scripts_disabled(context, policy, tenant_id):
        return DisabledSandboxManager()

    if config_id in {"", GLOBAL_DEFAULT_SANDBOX_CONFIG_ID}:
        return DisabledSandboxManager()
    if tenant_id == 0:
        raise ValueError(f"sandbox: resolve config {config_id!r}: missing workspace context")
    if resolver is None:
        raise RuntimeError(
            f"sandbox: resolve config {config_id!r}: per-tenant resolver unavailable"
        )
    try:
        return resolver.resolve(context, tenant_id, config_id)
    except Exception:
        logger.warning(
            "failed to resolve sandbox config config_id=%s tenant_id=%s",
            config_id,
            tenant_id,
            exc_info=True,
        )
        raise


def resolve_lite_sandbox(
    context: Any,
    policy: WorkspaceSandboxPolicy | None,
    tenant_id: int,
    config_id: str,
    options: SandboxResolveOptions,
) -> Any:
    if workspace_scripts_disabled(context, policy, tenant_id):
        return DisabledSandboxManager()
    if config_id.strip() == HOST_SKILL_TARGET_ID and options.host_skill_installer is not None:
        return options.host_skill_installer
    if _manager_type(options.lite_host_manager) == "host":
        return options.lite_host_manager
    return DisabledSandboxManager()


def resolve_sandbox_for_execution(
    context: Any,
    resolver: TenantSandboxConfigResolver | None,
    fallback_manager: Any,
    pinner: SessionSandboxPinner | None,
    tenant_id: int,
    session_id: str,
    agent_config_id: str,
    policy: WorkspaceSandboxPolicy | None = None,
    options: SandboxResolveOptions | None = None,
) -> tuple[Any, SandboxPin]:
    """Resolve the manager and sticky config pin used by one session.

    This covers the legacy per-session pin path. Allocation placements are a
    separate adapter and are not consulted here.
    """
    options = options or SandboxResolveOptions()
    if options.lite_only:
        return resolve_lite_sandbox(
            context, policy, tenant_id, agent_config_id, options
        ), SandboxPin()

    normalized_session_id = session_id.strip()
    if pinner is not None and normalized_session_id:
        pinned = pinner.read(normalized_session_id)
        if not pinned.is_zero:
            owner = pinned.tenant_or(tenant_id)
            manager = resolve_tenant_sandbox_for_config(
                context, resolver, fallback_manager, owner, pinned.config_id, policy
            )
            proven = _manager_type(manager) in NAMED_BACKEND_TYPES
            if proven and pinned.tenant_id == 0 and owner != 0:
                try:
                    pinner.record_owner(normalized_session_id, owner)
                except Exception:
                    logger.warning(
                        "failed to persist sandbox pin owner session_id=%s tenant_id=%s",
                        normalized_session_id,
                        owner,
                        exc_info=True,
                    )
                pinned = SandboxPin(pinned.config_id, owner)
            return manager, pinned

    config_id = agent_config_id.strip()
    if not has_named_sandbox_config(config_id):
        if workspace_scripts_disabled(context, policy, tenant_id):
            return DisabledSandboxManager(), SandboxPin()
        if _manager_type(options.lite_host_manager) == "host":
            return options.lite_host_manager, SandboxPin()
        return DisabledSandboxManager(), SandboxPin()

    candidate = SandboxPin(config_id=config_id, tenant_id=tenant_id)
    manager = resolve_tenant_sandbox_for_config(
        context, resolver, fallback_manager, tenant_id, config_id, policy
    )
    if manager is None or _manager_type(manager) not in NAMED_BACKEND_TYPES:
        return manager, candidate
    if pinner is None or not normalized_session_id:
        return manager, candidate

    winner = pinner.pin(normalized_session_id, candidate)
    if winner == candidate:
        return manager, winner
    winner_manager = resolve_tenant_sandbox_for_config(
        context,
        resolver,
        fallback_manager,
        winner.tenant_or(tenant_id),
        winner.config_id,
        policy,
    )
    return winner_manager, winner


def has_named_sandbox_config(config_id: str) -> bool:
    normalized = config_id.strip()
    return bool(normalized) and normalized not in {
        GLOBAL_DEFAULT_SANDBOX_CONFIG_ID,
        HOST_SKILL_TARGET_ID,
    }


def _manager_type(manager: Any) -> str:
    if manager is None:
        return ""
    get_type = getattr(manager, "get_type", None)
    if callable(get_type):
        return str(get_type()).strip().lower()
    return str(getattr(manager, "sandbox_type", "")).strip().lower()


__all__ = [
    "DisabledSandboxManager",
    "GLOBAL_DEFAULT_SANDBOX_CONFIG_ID",
    "HOST_SKILL_TARGET_ID",
    "NAMED_BACKEND_TYPES",
    "PinnedSessionSandboxResolver",
    "SandboxResolveOptions",
    "TenantSandboxConfigResolver",
    "WorkspaceSandboxPolicy",
    "resolve_tenant_sandbox_for_config",
    "resolve_lite_sandbox",
    "resolve_sandbox_for_execution",
    "has_named_sandbox_config",
    "workspace_scripts_disabled",
]
