"""Tenant and workspace policy for resolving explicit sandbox configs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import logging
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


@dataclass(frozen=True, slots=True)
class SandboxPlacementRequest:
    session_tenant_id: int
    session_id: str
    config_tenant_id: int
    config_id: str


@dataclass(frozen=True, slots=True)
class SandboxAssignment:
    session_id: str
    config_tenant_id: int
    config_id: str
    released_at: datetime | None = None


class SessionSandboxPlacer(Protocol):
    def place(self, context: Any, request: SandboxPlacementRequest) -> SandboxAssignment: ...

    def lookup(self, context: Any, session_id: str) -> SandboxAssignment | None: ...


class SandboxSessionDeletedError(RuntimeError):
    """The assignment exists but has already been released for deletion."""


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
        placer: SessionSandboxPlacer | None = None,
        session_tenant_for_context: Callable[[Any, int], int] | None = None,
    ) -> None:
        self._tenant_config_resolver = tenant_config_resolver
        self._pinner = pinner
        self._fallback_manager = fallback_manager
        self._policy = policy
        self._options = options or SandboxResolveOptions()
        self._placer = placer
        self._session_tenant_for_context = session_tenant_for_context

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
            self._placer,
            self._session_tenant_for_context(context, tenant_id)
            if self._session_tenant_for_context is not None
            else None,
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
    placer: SessionSandboxPlacer | None = None,
    session_tenant_id: int | None = None,
) -> tuple[Any, SandboxPin]:
    """Resolve the manager and sticky config pin used by one session.

    A placer, when configured, is authoritative before the legacy pin row.
    """
    options = options or SandboxResolveOptions()
    if options.lite_only:
        return resolve_lite_sandbox(
            context, policy, tenant_id, agent_config_id, options
        ), SandboxPin()

    normalized_session_id = session_id.strip()
    if placer is not None and pinner is not None and normalized_session_id:
        assignment = placer.lookup(context, normalized_session_id)
        if assignment is not None:
            if assignment.released_at is not None:
                raise SandboxSessionDeletedError(
                    f"sandbox: session {normalized_session_id} is being deleted"
                )
            pin = SandboxPin(assignment.config_id, assignment.config_tenant_id)
            manager = resolve_tenant_sandbox_for_config(
                context,
                resolver,
                fallback_manager,
                pin.tenant_id,
                pin.config_id,
                policy,
            )
            return manager, pin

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
            if proven and placer is not None:
                return _place_and_resolve(
                    context,
                    resolver,
                    fallback_manager,
                    policy,
                    placer,
                    normalized_session_id,
                    pinned,
                    manager,
                    session_tenant_id or 0,
                )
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

    if placer is not None:
        return _place_and_resolve(
            context,
            resolver,
            fallback_manager,
            policy,
            placer,
            normalized_session_id,
            candidate,
            manager,
            session_tenant_id or 0,
        )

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


def _place_and_resolve(
    context: Any,
    resolver: TenantSandboxConfigResolver | None,
    fallback_manager: Any,
    policy: WorkspaceSandboxPolicy | None,
    placer: SessionSandboxPlacer,
    session_id: str,
    candidate: SandboxPin,
    candidate_manager: Any,
    session_tenant_id: int,
) -> tuple[Any, SandboxPin]:
    if session_tenant_id <= 0:
        raise ValueError(f"sandbox: placing session {session_id} needs its tenant")
    assignment = placer.place(
        context,
        SandboxPlacementRequest(
            session_tenant_id=session_tenant_id,
            session_id=session_id,
            config_tenant_id=candidate.tenant_id,
            config_id=candidate.config_id,
        ),
    )
    winner = SandboxPin(assignment.config_id, assignment.config_tenant_id)
    if (
        winner.config_id == candidate.config_id
        and winner.tenant_or(session_tenant_id) == candidate.tenant_or(session_tenant_id)
    ):
        return candidate_manager, winner
    manager = resolve_tenant_sandbox_for_config(
        context,
        resolver,
        fallback_manager,
        winner.tenant_or(session_tenant_id),
        winner.config_id,
        policy,
    )
    return manager, winner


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
    raw_type = get_type() if callable(get_type) else getattr(manager, "sandbox_type", "")
    return str(getattr(raw_type, "value", raw_type)).strip().lower()


__all__ = [
    "DisabledSandboxManager",
    "GLOBAL_DEFAULT_SANDBOX_CONFIG_ID",
    "HOST_SKILL_TARGET_ID",
    "NAMED_BACKEND_TYPES",
    "PinnedSessionSandboxResolver",
    "SandboxResolveOptions",
    "SandboxAssignment",
    "SandboxPlacementRequest",
    "SandboxSessionDeletedError",
    "SessionSandboxPlacer",
    "TenantSandboxConfigResolver",
    "WorkspaceSandboxPolicy",
    "resolve_tenant_sandbox_for_config",
    "resolve_lite_sandbox",
    "resolve_sandbox_for_execution",
    "has_named_sandbox_config",
    "workspace_scripts_disabled",
]
