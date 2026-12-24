"""Sanitize tenant sandbox settings before persistence.

Ported from ``internal/application/service/tenant_sandbox_config.go``. The
service function is pure apart from explicitly supplied deployment gates and
the default AES/environment providers.
"""

from __future__ import annotations

from collections.abc import Callable

from rag_agentic.application.repository.tenant_sandbox_config import get_system_aes_key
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
)


class SandboxConfigBadRequestError(ValueError):
    """A tenant sandbox config is syntactically valid JSON but not acceptable."""


class DockerSandboxDisabledError(SandboxConfigValidationError):
    """Docker backend is unavailable until a deployment administrator enables it."""


_DOCKER_DISABLED_MESSAGE = (
    "sandbox: docker backend is disabled; enable it in System Settings or set "
    f"{DOCKER_BACKEND_ENABLED_ENV}=true"
)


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
    "DockerSandboxDisabledError",
    "SandboxConfigBadRequestError",
    "sanitize_sandbox_config",
]
