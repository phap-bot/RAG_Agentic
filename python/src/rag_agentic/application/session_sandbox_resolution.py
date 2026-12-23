"""Tenant and workspace policy for resolving explicit sandbox configs."""

from __future__ import annotations

import logging
from typing import Any, Protocol


logger = logging.getLogger(__name__)
GLOBAL_DEFAULT_SANDBOX_CONFIG_ID = "-"


class WorkspaceSandboxPolicy(Protocol):
    def workspace_scripts_disabled(self, context: Any, tenant_id: int) -> bool: ...


class TenantSandboxConfigResolver(Protocol):
    def resolve(self, context: Any, tenant_id: int, config_id: str) -> Any: ...


class DisabledSandboxManager:
    """Manager sentinel returned when the workspace has no active sandbox."""

    sandbox_type = "disabled"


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


__all__ = [
    "DisabledSandboxManager",
    "GLOBAL_DEFAULT_SANDBOX_CONFIG_ID",
    "TenantSandboxConfigResolver",
    "WorkspaceSandboxPolicy",
    "resolve_tenant_sandbox_for_config",
    "workspace_scripts_disabled",
]
