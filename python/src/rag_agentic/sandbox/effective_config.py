"""Resolve tenant sandbox settings into the runtime provider configuration.

Ported from ``internal/sandbox/tenant_config.go`` and its directly called
defaults, Docker endpoint checks and skill-image override helpers.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
from threading import Lock

from rag_agentic.sandbox.config_validation import (
    IncompleteSandboxConfigError,
    SandboxConfigValidationError,
    SandboxType,
    parse_sandbox_type,
    normalize_cube_dns_servers,
)
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    UnsafeOutboundURLError,
    validate_outbound_url,
)
from rag_agentic.sandbox.resolved_network import RemoteNetworkPolicy, resolve_network_policy
from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MEMORY_LIMIT_BYTES = 256 * 1024 * 1024
DEFAULT_CPU_LIMIT = 1.0
DEFAULT_DOCKER_IMAGE = "wechatopenai/weknora-sandbox:main"
DEFAULT_DOCKER_HOST = "unix:///var/run/docker.sock"
DEFAULT_CUBE_SANDBOX_TTL_SECONDS = 30 * 60
DEFAULT_CUBE_HTTP_TIMEOUT_SECONDS = 30
DEFAULT_E2B_SANDBOX_TTL_SECONDS = 5 * 60
DEFAULT_E2B_HTTP_TIMEOUT_SECONDS = 30
DEFAULT_DOCKER_SANDBOX_TTL_SECONDS = 30 * 60
DEFAULT_DOCKER_HTTP_TIMEOUT_SECONDS = 30
DEFAULT_DOCKER_MEMORY_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_DOCKER_CPU_LIMIT = 2.0
DEFAULT_DOCKER_PIDS_LIMIT = 512
DEFAULT_TERMINAL_IDLE_DISCONNECT_SECONDS = 15 * 60
MIN_TERMINAL_IDLE_DISCONNECT_SECONDS = 60
MAX_TERMINAL_IDLE_DISCONNECT_SECONDS = 24 * 60 * 60
PRIVATE_ENDPOINTS_ENV = "WEKNORA_SANDBOX_ALLOW_PRIVATE_ENDPOINTS"
DOCKER_BACKEND_ENABLED_ENV = "WEKNORA_SANDBOX_DOCKER_ENABLED"
DOCKER_LOCAL_DAEMON_IDENTITY = "local-daemon"
_docker_override_lock = Lock()
_docker_backend_override: bool | None = None


@dataclass(slots=True)
class EffectiveSandboxConfig:
    """Provider runtime config built from global defaults and tenant settings."""

    sandbox_type: SandboxType = SandboxType.DISABLED
    default_timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    terminal_idle_disconnect_seconds: int = 0
    desktop_enabled: bool = False
    allow_private_endpoints: bool = False
    docker_image: str = DEFAULT_DOCKER_IMAGE
    docker_host: str = ""
    docker_tls_cert_path: str = ""
    docker_cpu_limit: float = 0.0
    docker_memory_bytes: int = 0
    docker_pids_limit: int = 0
    docker_network_mode: str = ""
    docker_runtime: str = ""
    docker_idle_ttl_seconds: int = 0
    docker_http_timeout_seconds: int = 0
    max_memory_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES
    max_cpu: float = DEFAULT_CPU_LIMIT
    env_vars: dict[str, str] = field(default_factory=dict)
    network: RemoteNetworkPolicy = field(default_factory=RemoteNetworkPolicy)
    cube_api_url: str = ""
    cube_proxy_url: str = ""
    cube_sandbox_domain: str = ""
    cube_api_key: str = ""
    cube_template: str = ""
    cube_sandbox_ttl_seconds: int = DEFAULT_CUBE_SANDBOX_TTL_SECONDS
    cube_http_timeout_seconds: int = DEFAULT_CUBE_HTTP_TIMEOUT_SECONDS
    cube_dns_servers: list[str] | None = None
    e2b_api_key: str = ""
    e2b_api_url: str = ""
    e2b_sandbox_domain: str = ""
    e2b_proxy_url: str = ""
    e2b_template: str = ""
    template_from_snapshot: bool = False
    e2b_sandbox_ttl_seconds: int = 0
    e2b_http_timeout_seconds: int = 0


def default_config() -> EffectiveSandboxConfig:
    """Build the deployment baseline, with explicit safe network defaults."""
    result = EffectiveSandboxConfig()
    result.network = resolve_network_policy(None)
    return result


def set_docker_backend_enabled(enabled: bool) -> None:
    """Apply the resolved System Settings value process-wide."""
    global _docker_backend_override
    with _docker_override_lock:
        _docker_backend_override = bool(enabled)


def clear_docker_backend_enabled_override() -> None:
    """Return Docker gate resolution to the process environment."""
    global _docker_backend_override
    with _docker_override_lock:
        _docker_backend_override = None


def docker_backend_enabled(environ: dict[str, str] | None = None) -> bool:
    """Resolve DB-pushed setting before the deployment environment fallback."""
    with _docker_override_lock:
        override = _docker_backend_override
    if override is not None:
        return override
    env = os.environ if environ is None else environ
    value = env.get(DOCKER_BACKEND_ENABLED_ENV, "").strip().lower()
    if value in {"1", "t", "true"}:
        return True
    if value in {"0", "f", "false"}:
        return False
    return False


def check_private_endpoint_policy(config: TenantSandboxConfig | None) -> None:
    if config is not None and config.allow_private_endpoints and os.getenv(PRIVATE_ENDPOINTS_ENV, "").lower() != "true":
        raise UnsafeOutboundURLError(
            "sandbox: unsafe outbound URL: private sandbox endpoints require deployment opt-in "
            f"({PRIVATE_ENDPOINTS_ENV})"
        )


def resolve_effective_config(
    tenant: TenantSandboxConfig | None,
    global_config: EffectiveSandboxConfig | None,
) -> EffectiveSandboxConfig:
    """Resolve an isolated backend config or reject unsafe/incomplete input."""
    if global_config is None:
        raise SandboxConfigValidationError("sandbox: global config is required")
    check_private_endpoint_policy(tenant)
    effective = deepcopy(global_config)
    if tenant is None:
        effective.network = resolve_network_policy(None)
        return effective

    _clear_provider_fields(effective)
    if tenant.sandbox_type:
        effective.sandbox_type = parse_sandbox_type(tenant.sandbox_type)
    if tenant.default_timeout_sec > 0:
        effective.default_timeout_seconds = tenant.default_timeout_sec
    effective.terminal_idle_disconnect_seconds = _effective_terminal_idle_disconnect(
        tenant.terminal_idle_disconnect_sec
    )
    effective.allow_private_endpoints = tenant.allow_private_endpoints
    effective.desktop_enabled = tenant.desktop_enabled
    effective.network = resolve_network_policy(tenant.network)
    if tenant.env_vars is not None:
        effective.env_vars = dict(tenant.env_vars)

    if tenant.cube is not None:
        cube = tenant.cube
        _override_url(effective, "cube_api_url", cube.api_url)
        _override_url(effective, "cube_proxy_url", cube.proxy_url)
        _override_string(effective, "cube_sandbox_domain", cube.sandbox_domain)
        _override_string(effective, "cube_api_key", cube.api_key)
        _override_string(effective, "cube_template", cube.template_id)
        _override_seconds(effective, "cube_http_timeout_seconds", cube.http_timeout_sec)
        _override_seconds(effective, "cube_sandbox_ttl_seconds", cube.cube_sandbox_ttl_seconds)
        effective.cube_dns_servers = normalize_cube_dns_servers(cube.dns_servers)

    if tenant.e2b is not None:
        e2b = tenant.e2b
        _override_url(effective, "e2b_api_url", e2b.api_url)
        _override_url(effective, "e2b_proxy_url", e2b.proxy_url)
        _override_string(effective, "e2b_sandbox_domain", e2b.sandbox_domain)
        _override_string(effective, "e2b_api_key", e2b.api_key)
        _override_string(effective, "e2b_template", e2b.template_id)
        _override_seconds(effective, "e2b_http_timeout_seconds", e2b.http_timeout_sec)
        _override_seconds(effective, "e2b_sandbox_ttl_seconds", e2b.e2b_sandbox_ttl_seconds)

    if tenant.docker is not None:
        docker = tenant.docker
        _override_string(effective, "docker_image", docker.image)
        validate_docker_network_mode(docker.network_mode)
        _override_string(effective, "docker_host", docker.host)
        _override_string(effective, "docker_tls_cert_path", docker.tls_cert_path)
        _override_string(effective, "docker_network_mode", docker.network_mode)
        _override_string(effective, "docker_runtime", docker.runtime)
        if docker.cpu_limit > 0:
            effective.docker_cpu_limit = docker.cpu_limit
        if docker.memory_limit_mb > 0:
            effective.docker_memory_bytes = docker.memory_limit_mb * 1024 * 1024
        if docker.pids_limit > 0:
            effective.docker_pids_limit = docker.pids_limit
        _override_seconds(effective, "docker_idle_ttl_seconds", docker.idle_ttl_seconds)
        _override_seconds(effective, "docker_http_timeout_seconds", docker.http_timeout_sec)

    if effective.sandbox_type is SandboxType.CUBE:
        _apply_cube_defaults(effective)
    elif effective.sandbox_type is SandboxType.E2B:
        _apply_e2b_defaults(effective)
    elif effective.sandbox_type is SandboxType.DOCKER:
        _apply_docker_defaults(effective)

    effective.template_from_snapshot = False
    if effective.sandbox_type is SandboxType.CUBE:
        snapshot = _skill_image_template_override(
            tenant, "cube", effective.cube_api_key, effective.cube_api_url
        )
        if snapshot:
            effective.cube_template = snapshot
            effective.template_from_snapshot = True
    elif effective.sandbox_type is SandboxType.E2B:
        snapshot = _skill_image_template_override(
            tenant, "e2b", effective.e2b_api_key, effective.e2b_api_url
        )
        if snapshot:
            effective.e2b_template = snapshot
            effective.template_from_snapshot = True
    elif effective.sandbox_type is SandboxType.DOCKER:
        snapshot = docker_skill_image_override(tenant)
        if snapshot:
            effective.docker_image = snapshot

    _require_complete_config(effective)
    if effective.sandbox_type is SandboxType.DOCKER:
        validate_docker_host(effective.docker_host, effective.allow_private_endpoints)
        validate_docker_remote_tls(effective.docker_host, effective.docker_tls_cert_path)
        apply_docker_network_policy(effective)
    return effective


def effective_template_id(config: EffectiveSandboxConfig | None) -> str:
    if config is None:
        return ""
    if config.sandbox_type is SandboxType.CUBE:
        return config.cube_template
    if config.sandbox_type is SandboxType.E2B:
        return config.e2b_template
    if config.sandbox_type is SandboxType.DOCKER:
        return config.docker_image
    return ""


def validate_docker_network_mode(mode: str) -> None:
    if mode.strip().lower() not in ("", "bridge", "none"):
        raise SandboxConfigValidationError(
            f'sandbox: docker network mode {mode!r} is not allowed; use "bridge" or "none"'
        )


def validate_docker_host(host: str, allow_private: bool) -> None:
    trimmed = host.strip()
    if not trimmed:
        return
    scheme, separator, address = trimmed.partition("://")
    if not separator:
        raise SandboxConfigValidationError(
            f'sandbox: docker host {host!r} must include a scheme (unix:// or tcp://)'
        )
    lowered = scheme.lower()
    if lowered == "unix":
        if not address.startswith("/"):
            raise SandboxConfigValidationError(
                f"sandbox: docker unix socket path {address!r} must be absolute"
            )
        return
    if lowered in ("tcp", "http", "https"):
        validate_outbound_url(f"http://{address}", OutboundURLPolicy(allow_private))
        return
    raise SandboxConfigValidationError(f"sandbox: unsupported docker host scheme {scheme!r}")


def validate_docker_remote_tls(host: str, tls_cert_path: str) -> None:
    trimmed = host.strip()
    scheme, separator, _ = trimmed.partition("://")
    if separator and scheme.lower() in ("tcp", "http", "https") and not tls_cert_path.strip():
        raise SandboxConfigValidationError(
            f"sandbox: remote docker host {host!r} requires a TLS certificate directory"
        )


def detect_local_docker_host(environ: dict[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    host = env.get("DOCKER_HOST", "").strip()
    if host:
        return host
    config_dir = env.get("DOCKER_CONFIG", "").strip()
    if not config_dir:
        config_dir = str(Path.home() / ".docker")
    name = env.get("DOCKER_CONTEXT", "").strip()
    if not name:
        try:
            current = json.loads((Path(config_dir) / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            current = {}
        name = str(current.get("currentContext", "")).strip()
    if name and name != "default":
        meta_dir = Path(config_dir) / "contexts" / "meta"
        try:
            entries = list(meta_dir.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.is_dir():
                continue
            try:
                metadata = json.loads((entry / "meta.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if metadata.get("Name") == name:
                endpoint = metadata.get("Endpoints", {}).get("docker", {}).get("Host", "")
                if endpoint and endpoint.strip():
                    return endpoint.strip()
    return DEFAULT_DOCKER_HOST


def skill_image_fingerprint(provider: str, api_key: str, api_url: str) -> str:
    material = "\n".join(value.strip() for value in (provider, api_key, api_url))
    return hashlib.sha256(material.encode()).hexdigest()


def docker_skill_image_override(config: TenantSandboxConfig | None) -> str:
    if config is None or config.docker is None:
        return ""
    host = config.docker.host.strip() or DOCKER_LOCAL_DAEMON_IDENTITY
    tls = config.docker.tls_cert_path.strip()
    return _skill_image_template_override(config, "docker", tls, host)


def _skill_image_template_override(
    config: TenantSandboxConfig,
    provider: str,
    api_key: str,
    api_url: str,
) -> str:
    image = config.skill_image
    if image is None or not image.snapshot_id.strip() or not image.owner_fingerprint:
        return ""
    if image.owner_fingerprint != skill_image_fingerprint(provider, api_key, api_url):
        return ""
    return image.snapshot_id.strip()


def _clear_provider_fields(config: EffectiveSandboxConfig) -> None:
    config.docker_image = ""
    config.docker_host = ""
    config.docker_tls_cert_path = ""
    config.docker_network_mode = ""
    config.docker_runtime = ""
    config.docker_cpu_limit = 0
    config.docker_memory_bytes = 0
    config.docker_pids_limit = 0
    config.docker_idle_ttl_seconds = 0
    config.docker_http_timeout_seconds = 0
    config.cube_api_url = ""
    config.cube_proxy_url = ""
    config.cube_sandbox_domain = ""
    config.cube_api_key = ""
    config.cube_template = ""
    config.cube_sandbox_ttl_seconds = 0
    config.cube_http_timeout_seconds = 0
    config.cube_dns_servers = None
    config.e2b_api_url = ""
    config.e2b_proxy_url = ""
    config.e2b_sandbox_domain = ""
    config.e2b_api_key = ""
    config.e2b_template = ""
    config.e2b_sandbox_ttl_seconds = 0
    config.e2b_http_timeout_seconds = 0
    config.network = RemoteNetworkPolicy()


def _override_string(config: EffectiveSandboxConfig, field_name: str, value: str) -> None:
    if value:
        setattr(config, field_name, value)


def _override_seconds(config: EffectiveSandboxConfig, field_name: str, value: int) -> None:
    if value > 0:
        setattr(config, field_name, value)


def _override_url(config: EffectiveSandboxConfig, field_name: str, value: str) -> None:
    if value:
        validate_outbound_url(value, OutboundURLPolicy(config.allow_private_endpoints))
        setattr(config, field_name, value)


def _apply_cube_defaults(config: EffectiveSandboxConfig) -> None:
    if config.cube_sandbox_ttl_seconds <= 0:
        config.cube_sandbox_ttl_seconds = DEFAULT_CUBE_SANDBOX_TTL_SECONDS
    if config.cube_http_timeout_seconds <= 0:
        config.cube_http_timeout_seconds = DEFAULT_CUBE_HTTP_TIMEOUT_SECONDS


def _apply_e2b_defaults(config: EffectiveSandboxConfig) -> None:
    if config.e2b_sandbox_ttl_seconds <= 0:
        config.e2b_sandbox_ttl_seconds = DEFAULT_E2B_SANDBOX_TTL_SECONDS
    if config.e2b_http_timeout_seconds <= 0:
        config.e2b_http_timeout_seconds = DEFAULT_E2B_HTTP_TIMEOUT_SECONDS


def _apply_docker_defaults(config: EffectiveSandboxConfig) -> None:
    if not config.docker_host:
        config.docker_host = detect_local_docker_host()
    if config.docker_cpu_limit <= 0:
        config.docker_cpu_limit = DEFAULT_DOCKER_CPU_LIMIT
    if config.docker_memory_bytes <= 0:
        config.docker_memory_bytes = DEFAULT_DOCKER_MEMORY_LIMIT_BYTES
    if config.docker_pids_limit <= 0:
        config.docker_pids_limit = DEFAULT_DOCKER_PIDS_LIMIT
    if config.docker_idle_ttl_seconds <= 0:
        config.docker_idle_ttl_seconds = DEFAULT_DOCKER_SANDBOX_TTL_SECONDS
    if config.docker_http_timeout_seconds <= 0:
        config.docker_http_timeout_seconds = DEFAULT_DOCKER_HTTP_TIMEOUT_SECONDS


def _effective_terminal_idle_disconnect(seconds: int) -> int:
    if seconds <= 0:
        return DEFAULT_TERMINAL_IDLE_DISCONNECT_SECONDS
    return min(max(seconds, MIN_TERMINAL_IDLE_DISCONNECT_SECONDS), MAX_TERMINAL_IDLE_DISCONNECT_SECONDS)


def _require_complete_config(config: EffectiveSandboxConfig) -> None:
    missing: list[str] = []
    if config.sandbox_type is SandboxType.CUBE:
        for name, value in (
            ("api_url", config.cube_api_url),
            ("proxy_url", config.cube_proxy_url),
            ("sandbox_domain", config.cube_sandbox_domain),
            ("template_id", config.cube_template),
        ):
            if not value.strip():
                missing.append(name)
    elif config.sandbox_type is SandboxType.E2B:
        for name, value in (("api_key", config.e2b_api_key), ("template_id", config.e2b_template)):
            if not value.strip():
                missing.append(name)
    elif config.sandbox_type is SandboxType.DOCKER and not config.docker_image.strip():
        missing.append("image")
    if missing:
        fields = ", ".join(missing)
        raise IncompleteSandboxConfigError(
            f"sandbox: config is missing required fields: {config.sandbox_type} backend requires {fields}"
        )


def apply_docker_network_policy(config: EffectiveSandboxConfig) -> None:
    if config.docker_network_mode.strip().lower() == "none":
        config.network.allow_internet_access = False


__all__ = [
    "DOCKER_BACKEND_ENABLED_ENV",
    "EffectiveSandboxConfig",
    "apply_docker_network_policy",
    "check_private_endpoint_policy",
    "default_config",
    "detect_local_docker_host",
    "docker_backend_enabled",
    "docker_skill_image_override",
    "effective_template_id",
    "resolve_effective_config",
    "skill_image_fingerprint",
    "set_docker_backend_enabled",
    "clear_docker_backend_enabled_override",
    "validate_docker_host",
    "validate_docker_network_mode",
    "validate_docker_remote_tls",
]
