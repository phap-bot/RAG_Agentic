"""Validation primitives for tenant sandbox configuration.

Ported from ``internal/sandbox/tenant_config.go``, ``cube_dns.go`` and
``config_required.go``. These functions are pure; service-level policy and
provider runtime resolution live in separate application boundaries.
"""

from __future__ import annotations

from enum import StrEnum
import ipaddress

from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


class SandboxConfigValidationError(ValueError):
    """A stored sandbox configuration cannot be resolved safely."""


class UnsupportedSandboxTypeError(SandboxConfigValidationError):
    """The configured backend type is unknown."""


class IncompleteSandboxConfigError(SandboxConfigValidationError):
    """A named backend is missing fields required to create a client."""


class SandboxType(StrEnum):
    CUBE = "cube"
    E2B = "e2b"
    DOCKER = "docker"
    HOST = "host"
    DISABLED = "disabled"


def parse_sandbox_type(raw: str) -> SandboxType:
    """Parse a stored backend value without trimming or silently defaulting."""
    try:
        return SandboxType(raw)
    except ValueError as exc:
        raise UnsupportedSandboxTypeError(
            f"sandbox: unsupported sandbox type {raw!r}"
        ) from exc


def normalize_cube_dns_servers(raw: list[str] | None) -> list[str] | None:
    """Trim, validate, canonicalize and deduplicate Cube DNS IP addresses."""
    if not raw:
        return None
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        value = item.strip()
        if not value:
            continue
        try:
            canonical = str(ipaddress.ip_address(value))
        except ValueError as exc:
            raise SandboxConfigValidationError(
                f"sandbox: invalid cube DNS server {item!r} (need an IP address)"
            ) from exc
        if canonical not in seen:
            seen.add(canonical)
            result.append(canonical)
    return result or None


def missing_required_fields(config: TenantSandboxConfig | None) -> list[str]:
    """List required fields for the configured provider, in stable order."""
    if config is None:
        return []
    missing: list[str] = []

    def require(name: str, value: str) -> None:
        if not value.strip():
            missing.append(name)

    backend = config.sandbox_type
    if backend == SandboxType.CUBE:
        cube = config.cube
        require("api_url", cube.api_url if cube else "")
        require("proxy_url", cube.proxy_url if cube else "")
        require("sandbox_domain", cube.sandbox_domain if cube else "")
        require("template_id", cube.template_id if cube else "")
    elif backend == SandboxType.E2B:
        e2b = config.e2b
        require("api_key", e2b.api_key if e2b else "")
        require("template_id", e2b.template_id if e2b else "")
    elif backend == SandboxType.DOCKER:
        docker = config.docker
        require("image", docker.image if docker else "")
    return missing


def require_complete_config(config: TenantSandboxConfig | None) -> None:
    """Raise the Go-compatible incomplete-config message when fields are absent."""
    missing = missing_required_fields(config)
    if missing:
        backend = config.sandbox_type if config else ""
        raise IncompleteSandboxConfigError(
            f"sandbox: config is missing required fields: {backend} backend requires "
            + ", ".join(missing)
        )


__all__ = [
    "IncompleteSandboxConfigError",
    "SandboxConfigValidationError",
    "SandboxType",
    "UnsupportedSandboxTypeError",
    "missing_required_fields",
    "normalize_cube_dns_servers",
    "parse_sandbox_type",
    "require_complete_config",
]
