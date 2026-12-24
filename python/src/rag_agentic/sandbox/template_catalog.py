"""Provider-neutral template catalog values and deterministic selection rules.

Ported from ``internal/sandbox/template_catalog.go`` and the template helpers
in ``internal/application/service/tenant_sandbox_config.go``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable

from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


STANDARD_TEMPLATE_NAME = "weknora"
DESKTOP_TEMPLATE_NAME = "weknora-desktop"
DEFAULT_DOCKER_IMAGE = "wechatopenai/weknora-sandbox:main"


@dataclass(slots=True)
class RemoteTemplate:
    id: str
    name: str
    status: str = ""
    version: str = ""
    image: str = ""
    created_at: str = ""
    updated_at: str = ""
    standard: bool = False
    desktop: bool = False
    error: str = ""
    instance_type: str = ""
    network_type: str = ""
    allow_internet_access: bool | None = None


@dataclass(frozen=True, slots=True)
class SandboxIdentity:
    provider: str = ""
    allow_private_endpoints: bool = False
    api_url: str = ""
    api_key: str = ""
    sandbox_domain: str = ""
    proxy_url: str = ""


def sandbox_identity(config: TenantSandboxConfig | None) -> SandboxIdentity:
    """Project only fields that determine whether an existing sandbox is operable."""
    if config is None:
        return SandboxIdentity()
    identity = SandboxIdentity(
        provider=config.sandbox_type,
        allow_private_endpoints=config.allow_private_endpoints,
    )
    if config.sandbox_type == "cube" and config.cube is not None:
        return SandboxIdentity(
            identity.provider,
            identity.allow_private_endpoints,
            config.cube.api_url,
            config.cube.api_key,
            config.cube.sandbox_domain,
            config.cube.proxy_url,
        )
    if config.sandbox_type == "e2b" and config.e2b is not None:
        return SandboxIdentity(
            identity.provider,
            identity.allow_private_endpoints,
            config.e2b.api_url,
            config.e2b.api_key,
            config.e2b.sandbox_domain,
            config.e2b.proxy_url,
        )
    if config.sandbox_type == "docker" and config.docker is not None:
        return SandboxIdentity(
            identity.provider,
            identity.allow_private_endpoints,
            config.docker.host,
            config.docker.tls_cert_path,
        )
    return identity


def ensure_template_key(tenant_id: int, config: TenantSandboxConfig | None) -> str:
    """Return a stable, credential-safe singleflight key for one provider cluster."""
    value = sandbox_identity(config)
    encoded = json.dumps(
        [
            tenant_id,
            value.provider,
            value.allow_private_endpoints,
            value.api_url,
            value.api_key,
            value.sandbox_domain,
            value.proxy_url,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def template_status_rank(status: str) -> int:
    normalized = status.strip().lower()
    if normalized in {"ready", "available", "complete", "completed", "success", "succeeded"}:
        return 3
    if normalized in {"building", "waiting", "pending", "queued", "processing", "running"}:
        return 2
    if normalized in {"failed", "error", "cancelled", "canceled", "failure", "untagged"}:
        return 1
    return 0


def classify_weknora_template(name: str, image: str) -> tuple[bool, bool]:
    """Classify CLI/desktop templates, preferring provider names over image tags."""
    if _is_template_name(name, DESKTOP_TEMPLATE_NAME):
        return False, True
    if _is_template_name(name, STANDARD_TEMPLATE_NAME):
        return True, False
    if _is_desktop_template_image(image):
        return False, True
    if _is_standard_template_image(image):
        return True, False
    return False, False


def _is_template_name(name: str, expected: str) -> bool:
    trimmed = name.strip().strip("/")
    if trimmed.casefold() == expected:
        return True
    parts = trimmed.split("/")
    return len(parts) > 1 and parts[-1].casefold() == expected


def _is_standard_template_image(image: str) -> bool:
    candidate = _normalize_image_repository(image)
    return bool(candidate) and candidate == _normalize_image_repository(DEFAULT_DOCKER_IMAGE)


def _is_desktop_template_image(image: str) -> bool:
    if not _is_standard_template_image(image):
        return False
    tag = _image_tag(image).casefold()
    return (
        tag == "main-desktop"
        or tag.endswith("-desktop")
        or tag.endswith("-desktop-cube")
    )


def _image_tag(image: str) -> str:
    ref = image.strip().split("@", 1)[0]
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    return ref[colon + 1 :] if colon > slash else ""


def _normalize_image_repository(image: str) -> str:
    ref = image.strip().split("@", 1)[0]
    slash = ref.rfind("/")
    colon = ref.rfind(":")
    if colon > slash:
        ref = ref[:colon]
    parts = [part for part in ref.strip("/").split("/") if part]
    if len(parts) > 1 and ("." in parts[0] or ":" in parts[0] or parts[0] == "localhost"):
        parts = parts[1:]
    if len(parts) > 1 and parts[0].casefold() == "library":
        parts = parts[1:]
    return "/".join(parts).casefold()


def is_template_ready(status: str) -> bool:
    return template_status_rank(status) == 3


def is_template_build_failed(status: str) -> bool:
    return status.strip().lower() in {
        "failed",
        "failure",
        "error",
        "cancelled",
        "canceled",
        "untagged",
    }


def deduplicate_templates(items: Iterable[RemoteTemplate]) -> list[RemoteTemplate]:
    result: list[RemoteTemplate] = []
    index_by_id: dict[str, int] = {}
    for item in items:
        normalized_id = item.id.strip()
        if not normalized_id:
            result.append(item)
            continue
        index = index_by_id.get(normalized_id)
        if index is None:
            index_by_id[normalized_id] = len(result)
            result.append(item)
            continue
        current = result[index]
        current.standard = current.standard or item.standard
        current.desktop = current.desktop or item.desktop
        if template_status_rank(item.status) > template_status_rank(current.status):
            current.status = item.status
            current.version = item.version
            current.updated_at = item.updated_at
            current.error = item.error
        if not current.name.strip() or (
            current.name.casefold() == STANDARD_TEMPLATE_NAME
            and "/" in item.name
        ):
            current.name = item.name
        if not current.image:
            current.image = item.image
    return result


def pick_standard_template(items: Iterable[RemoteTemplate]) -> RemoteTemplate | None:
    return _pick_template(items, "standard")


def pick_desktop_template(items: Iterable[RemoteTemplate]) -> RemoteTemplate | None:
    return _pick_template(items, "desktop")


def _pick_template(items: Iterable[RemoteTemplate], attribute: str) -> RemoteTemplate | None:
    best: RemoteTemplate | None = None
    for item in items:
        if not getattr(item, attribute) or is_template_build_failed(item.status):
            continue
        if best is None or template_status_rank(item.status) > template_status_rank(best.status):
            best = item
    return best


def template_ids(items: Iterable[RemoteTemplate], *, desktop: bool = False) -> list[str]:
    field = "desktop" if desktop else "standard"
    return [item.id.strip() for item in items if getattr(item, field) and item.id.strip()]


def hide_superseded_templates(
    items: Iterable[RemoteTemplate], keep_id: str, *, desktop: bool = False
) -> list[RemoteTemplate]:
    keep_id = keep_id.strip()
    field = "desktop" if desktop else "standard"
    return [
        item
        for item in items
        if not getattr(item, field) or item.id.strip() == keep_id
    ]


def sort_templates(items: Iterable[RemoteTemplate]) -> list[RemoteTemplate]:
    return sorted(items, key=lambda item: (not item.standard, not item.desktop, item.name.lower()))


__all__ = [
    "DEFAULT_DOCKER_IMAGE",
    "DESKTOP_TEMPLATE_NAME",
    "STANDARD_TEMPLATE_NAME",
    "RemoteTemplate",
    "SandboxIdentity",
    "deduplicate_templates",
    "classify_weknora_template",
    "ensure_template_key",
    "hide_superseded_templates",
    "is_template_build_failed",
    "is_template_ready",
    "pick_desktop_template",
    "pick_standard_template",
    "sandbox_identity",
    "sort_templates",
    "template_ids",
    "template_status_rank",
]
