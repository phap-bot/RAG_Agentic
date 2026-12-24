"""Safe response masking and settings-form merge for tenant sandbox configs."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from rag_agentic.sandbox.network_policy import SandboxNetworkPolicy
from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


REDACTED_SECRET_PLACEHOLDER = "***"
_REENTER_SECRET_MESSAGE = (
    "re-enter sandbox secrets after changing their destination or when no matching secret exists"
)


class SandboxConfigMergeError(ValueError):
    """A redacted secret cannot safely be carried into the updated config."""


@dataclass(frozen=True, slots=True)
class _Destinations:
    backend: str
    cube_api: str
    cube_proxy: str
    cube_domain: str
    e2b_api: str
    e2b_proxy: str
    e2b_domain: str
    docker_host: str
    docker_tls: str
    allow_private: bool


def sandbox_config_for_response(
    config: TenantSandboxConfig | None, mask_secrets: bool
) -> TenantSandboxConfig | None:
    if config is None:
        return None
    result = deepcopy(config)
    if not mask_secrets:
        return result
    if result.cube is not None and result.cube.api_key:
        result.cube.api_key = REDACTED_SECRET_PLACEHOLDER
    if result.e2b is not None and result.e2b.api_key:
        result.e2b.api_key = REDACTED_SECRET_PLACEHOLDER
    if result.env_vars is not None:
        result.env_vars = {
            name: REDACTED_SECRET_PLACEHOLDER if value else ""
            for name, value in result.env_vars.items()
        }
    if result.network is not None:
        result.network = result.network.clone_with_secrets(
            lambda value: REDACTED_SECRET_PLACEHOLDER if value else ""
        )
    return result


def merge_sandbox_config_for_update(
    incoming: TenantSandboxConfig | None,
    existing: TenantSandboxConfig | None,
) -> TenantSandboxConfig | None:
    if incoming is None:
        return None
    result = deepcopy(incoming)
    destination_changed = existing is not None and _destinations_of(incoming) != _destinations_of(existing)

    def resolve(value: str, previous: str) -> str:
        if value not in ("", REDACTED_SECRET_PLACEHOLDER):
            return value
        if (destination_changed and previous) or (
            value == REDACTED_SECRET_PLACEHOLDER and not previous
        ):
            raise SandboxConfigMergeError(_REENTER_SECRET_MESSAGE)
        return previous

    if result.cube is not None:
        previous = existing.cube.api_key if existing is not None and existing.cube is not None else ""
        result.cube.api_key = resolve(result.cube.api_key, previous)
    if result.e2b is not None:
        previous = existing.e2b.api_key if existing is not None and existing.e2b is not None else ""
        result.e2b.api_key = resolve(result.e2b.api_key, previous)

    if result.env_vars:
        previous_env = existing.env_vars if existing is not None else {}
        result.env_vars = {
            name: resolve(value, previous_env.get(name, ""))
            for name, value in result.env_vars.items()
        }

    if result.network is not None:
        result.network = _merge_network_policy(
            result.network,
            existing.network if existing is not None else None,
            resolve,
        )

    result.skill_image = deepcopy(existing.skill_image) if existing is not None else None
    result.volume_mount = deepcopy(existing.volume_mount) if existing is not None else None
    if existing is not None:
        if not result.skill_rollout.strip():
            result.skill_rollout = existing.skill_rollout
        if not result.allocation_mode.strip():
            result.allocation_mode = existing.allocation_mode
        if result.user_sandbox_empty_retention_days == 0:
            result.user_sandbox_empty_retention_days = existing.user_sandbox_empty_retention_days
    return result


def _destinations_of(config: TenantSandboxConfig) -> _Destinations:
    cube = config.cube
    e2b = config.e2b
    docker = config.docker
    return _Destinations(
        backend=config.sandbox_type,
        cube_api=cube.api_url if cube is not None else "",
        cube_proxy=cube.proxy_url if cube is not None else "",
        cube_domain=cube.sandbox_domain if cube is not None else "",
        e2b_api=e2b.api_url if e2b is not None else "",
        e2b_proxy=e2b.proxy_url if e2b is not None else "",
        e2b_domain=e2b.sandbox_domain if e2b is not None else "",
        docker_host=docker.host if docker is not None else "",
        docker_tls=docker.tls_cert_path if docker is not None else "",
        allow_private=config.allow_private_endpoints,
    )


def _merge_network_policy(
    incoming: SandboxNetworkPolicy,
    existing: SandboxNetworkPolicy | None,
    resolve,
) -> SandboxNetworkPolicy:
    result = incoming.clone_with_secrets(lambda value: value)
    result.allow_public_inbound = False
    previous = existing or SandboxNetworkPolicy()

    for rule in result.cube_rules:
        for injection in rule.inject:
            stored_secret = ""
            for old_rule in previous.cube_rules:
                same_scope = (
                    old_rule.host == rule.host
                    and old_rule.sni == rule.sni
                    and old_rule.path == rule.path
                    and old_rule.scheme == rule.scheme
                    and old_rule.deny == rule.deny
                    and old_rule.audit == rule.audit
                    and old_rule.methods == rule.methods
                )
                if not same_scope:
                    continue
                for old_injection in old_rule.inject:
                    same_header = _network_secret_key(old_rule.name, old_injection.header) == (
                        _network_secret_key(rule.name, injection.header)
                    )
                    if same_header and old_injection.format == injection.format:
                        stored_secret = old_injection.secret
            injection.secret = resolve(injection.secret, stored_secret)

    stored_e2b: dict[str, str] = {}
    for rule in previous.e2b_host_rules:
        for name, value in rule.headers.items():
            stored_e2b[_network_secret_key(rule.host, name)] = value
    for rule in result.e2b_host_rules:
        for name, value in tuple(rule.headers.items()):
            rule.headers[name] = resolve(
                value, stored_e2b.get(_network_secret_key(rule.host, name), "")
            )
    return result


def _network_secret_key(parent: str, child: str) -> str:
    return parent.strip().lower() + "\x00" + child.strip().lower()


__all__ = [
    "REDACTED_SECRET_PLACEHOLDER",
    "SandboxConfigMergeError",
    "merge_sandbox_config_for_update",
    "sandbox_config_for_response",
]
