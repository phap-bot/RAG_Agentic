"""Typed tenant sandbox configuration and its Go-compatible JSON shape."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any, Mapping

from rag_agentic.sandbox.network_policy import (
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
)


SANDBOX_CONFIG_ID_GLOBAL_DEFAULT = "-"
SANDBOX_WORKSPACE_POLICY_CONFIG_NAME = "__workspace_scripts_policy__"
SKILL_ROLLOUT_NEXT_TURN = "next_turn"
SKILL_ROLLOUT_NEW_SESSION = "new_session"
SANDBOX_ALLOCATION_SESSION = "session"
SANDBOX_ALLOCATION_USER = "user"


@dataclass(slots=True)
class CubeSandboxConfig:
    api_url: str = ""
    proxy_url: str = ""
    sandbox_domain: str = ""
    api_key: str = ""
    template_id: str = ""
    http_timeout_sec: int = 0
    cube_sandbox_ttl_seconds: int = 0
    dns_servers: list[str] | None = None


@dataclass(slots=True)
class E2BSandboxConfig:
    api_url: str = ""
    sandbox_domain: str = ""
    api_key: str = ""
    template_id: str = ""
    proxy_url: str = ""
    http_timeout_sec: int = 0
    e2b_sandbox_ttl_seconds: int = 0


@dataclass(slots=True)
class DockerSandboxConfig:
    image: str = ""
    host: str = ""
    tls_cert_path: str = ""
    cpu_limit: float = 0.0
    memory_limit_mb: int = 0
    pids_limit: int = 0
    network_mode: str = ""
    runtime: str = ""
    idle_ttl_seconds: int = 0
    http_timeout_sec: int = 0


@dataclass(slots=True)
class VolumeMountConfig:
    enabled: bool = False
    mount_path: str = ""
    provider: str = ""
    volume_id: str = ""
    volume_name: str = ""
    volume_owner_fingerprint: str = ""


@dataclass(slots=True)
class SkillImageConfig:
    snapshot_id: str = ""
    generation: int = 0
    built_at: datetime = field(default_factory=lambda: datetime.min.replace(tzinfo=timezone.utc))
    base_template_id: str = ""
    owner_fingerprint: str = ""


@dataclass(slots=True)
class TenantSandboxConfig:
    sandbox_type: str = ""
    default_timeout_sec: int = 0
    terminal_idle_disconnect_sec: int = 0
    desktop_enabled: bool = False
    allow_private_endpoints: bool = False
    # None is Go's omitted/nil map; an explicit empty map stays distinguishable
    # because ResolveEffectiveConfig inherits deployment EnvVars only for nil.
    env_vars: dict[str, str] | None = None
    volume_mount: VolumeMountConfig | None = None
    skill_image: SkillImageConfig | None = None
    skill_rollout: str = ""
    allocation_mode: str = ""
    user_sandbox_empty_retention_days: int = 0
    network: SandboxNetworkPolicy | None = None
    cube: CubeSandboxConfig | None = None
    e2b: E2BSandboxConfig | None = None
    docker: DockerSandboxConfig | None = None

    def rebuilds_existing_on_skill_change(self) -> bool:
        return (
            self.allocation_mode.strip() != SANDBOX_ALLOCATION_USER
            and self.skill_rollout.strip() != SKILL_ROLLOUT_NEW_SESSION
        )

    def to_json_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key in (
            "sandbox_type",
            "default_timeout_sec",
            "terminal_idle_disconnect_sec",
            "desktop_enabled",
            "allow_private_endpoints",
            "skill_rollout",
            "allocation_mode",
            "user_sandbox_empty_retention_days",
        ):
            value = getattr(self, key)
            if value not in ("", 0, False):
                result[key] = value
        if self.env_vars:
            result["env_vars"] = dict(self.env_vars)
        for key in ("volume_mount", "skill_image", "network", "cube", "e2b", "docker"):
            value = getattr(self, key)
            if value is not None:
                result[key] = _nested_to_json(value)
        return result

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, Any]) -> TenantSandboxConfig:
        if not isinstance(payload, Mapping):
            raise TypeError("tenant sandbox config must be a JSON object")
        env_vars = payload.get("env_vars")
        if env_vars is not None and (not isinstance(env_vars, Mapping) or any(
            not isinstance(key, str) or not isinstance(value, str)
            for key, value in env_vars.items()
        )):
            raise TypeError("tenant sandbox config env_vars must map strings to strings")
        return cls(
            sandbox_type=_string(payload, "sandbox_type"),
            default_timeout_sec=_integer(payload, "default_timeout_sec"),
            terminal_idle_disconnect_sec=_integer(payload, "terminal_idle_disconnect_sec"),
            desktop_enabled=_boolean(payload, "desktop_enabled"),
            allow_private_endpoints=_boolean(payload, "allow_private_endpoints"),
            env_vars=dict(env_vars) if env_vars is not None else None,
            volume_mount=_nested_from_json(payload, "volume_mount", VolumeMountConfig),
            skill_image=_nested_from_json(payload, "skill_image", SkillImageConfig),
            skill_rollout=_string(payload, "skill_rollout"),
            allocation_mode=_string(payload, "allocation_mode"),
            user_sandbox_empty_retention_days=_integer(
                payload, "user_sandbox_empty_retention_days"
            ),
            network=_nested_from_json(payload, "network", SandboxNetworkPolicy),
            cube=_nested_from_json(payload, "cube", CubeSandboxConfig),
            e2b=_nested_from_json(payload, "e2b", E2BSandboxConfig),
            docker=_nested_from_json(payload, "docker", DockerSandboxConfig),
        )


def _nested_to_json(value: Any) -> dict[str, Any]:
    if isinstance(value, SandboxNetworkPolicy):
        result: dict[str, Any] = {}
        if value.deny_egress_by_default:
            result["deny_egress_by_default"] = True
        if value.allow_public_inbound:
            result["allow_public_inbound"] = True
        if value.allow_out:
            result["allow_out"] = list(value.allow_out)
        if value.deny_out:
            result["deny_out"] = list(value.deny_out)
        if value.cube_rules:
            result["cube_rules"] = [_nested_to_json(rule) for rule in value.cube_rules]
        if value.e2b_host_rules:
            result["e2b_host_rules"] = [_nested_to_json(rule) for rule in value.e2b_host_rules]
        return result
    if isinstance(value, CubeEgressRule):
        result = {"name": value.name}
        _put_nonempty(result, "scheme", value.scheme)
        _put_nonempty(result, "sni", value.sni)
        _put_nonempty(result, "host", value.host)
        _put_nonempty(result, "methods", value.methods)
        _put_nonempty(result, "path", value.path)
        _put_nonempty(result, "deny", value.deny)
        _put_nonempty(result, "audit", value.audit)
        if value.inject:
            result["inject"] = [_nested_to_json(item) for item in value.inject]
        return result
    if isinstance(value, E2BHostRule):
        result = {"host": value.host}
        _put_nonempty(result, "headers", value.headers)
        return result
    if isinstance(value, CubeHeaderInject):
        result = {"header": value.header, "secret": value.secret}
        _put_nonempty(result, "format", value.format)
        return result
    if isinstance(value, VolumeMountConfig):
        result = {"enabled": value.enabled}
        for key in ("mount_path", "provider", "volume_id", "volume_name", "volume_owner_fingerprint"):
            _put_nonempty(result, key, getattr(value, key))
        return result
    if isinstance(value, SkillImageConfig):
        result = {"built_at": _format_time(value.built_at)}
        for key in ("snapshot_id", "generation", "base_template_id", "owner_fingerprint"):
            _put_nonempty(result, key, getattr(value, key))
        return result
    result = {}
    for descriptor in fields(value):
        _put_nonempty(result, descriptor.name, getattr(value, descriptor.name))
    return result


def _nested_from_json(payload: Mapping[str, Any], key: str, cls):
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"tenant sandbox config {key} must be a JSON object")
    if cls is SandboxNetworkPolicy:
        return SandboxNetworkPolicy(
            deny_egress_by_default=_mapping_bool(value, "deny_egress_by_default"),
            allow_public_inbound=_mapping_bool(value, "allow_public_inbound"),
            allow_out=_string_list(value, "allow_out"),
            deny_out=_string_list(value, "deny_out"),
            cube_rules=[_cube_rule(item) for item in _mapping_list(value, "cube_rules")],
            e2b_host_rules=[_e2b_rule(item) for item in _mapping_list(value, "e2b_host_rules")],
        )
    fields = cls.__dataclass_fields__
    values = {}
    for name, descriptor in fields.items():
        if name not in value:
            continue
        default = descriptor.default
        incoming = value[name]
        if isinstance(default, bool) and type(incoming) is not bool:
            raise TypeError(f"tenant sandbox config {key}.{name} must be a boolean")
        if isinstance(default, int) and type(default) is int and type(incoming) is not int:
            raise TypeError(f"tenant sandbox config {key}.{name} must be an integer")
        if isinstance(default, float) and type(incoming) not in (int, float):
            raise TypeError(f"tenant sandbox config {key}.{name} must be a number")
        if isinstance(default, str) and not isinstance(incoming, str):
            raise TypeError(f"tenant sandbox config {key}.{name} must be a string")
        if name in {"dns_servers"} and incoming is not None and not (
            isinstance(incoming, list) and all(isinstance(item, str) for item in incoming)
        ):
            raise TypeError(f"tenant sandbox config {key}.{name} must be a string array")
        if name == "built_at":
            incoming = _parse_time(incoming)
        values[name] = incoming
    return cls(**values)


def _cube_rule(value: Any) -> CubeEgressRule:
    if not isinstance(value, Mapping):
        raise TypeError("tenant sandbox config network.cube_rules items must be objects")
    inject = value.get("inject", [])
    if not isinstance(inject, list) or any(not isinstance(item, Mapping) for item in inject):
        raise TypeError("tenant sandbox config network.cube_rules.inject must be an object array")
    return CubeEgressRule(
        name=_mapping_string(value, "name"),
        scheme=_mapping_string(value, "scheme"),
        sni=_mapping_string(value, "sni"),
        host=_mapping_string(value, "host"),
        methods=_mapping_string_list(value, "methods"),
        path=_mapping_string(value, "path"),
        deny=_mapping_bool(value, "deny"),
        audit=_mapping_string(value, "audit"),
        inject=[
            CubeHeaderInject(
                header=_mapping_string(item, "header"),
                secret=_mapping_string(item, "secret"),
                format=_mapping_string(item, "format"),
            )
            for item in inject
        ],
    )


def _e2b_rule(value: Any) -> E2BHostRule:
    if not isinstance(value, Mapping):
        raise TypeError("tenant sandbox config network.e2b_host_rules items must be objects")
    headers = value.get("headers", {})
    if not isinstance(headers, Mapping) or any(
        not isinstance(name, str) or not isinstance(secret, str)
        for name, secret in headers.items()
    ):
        raise TypeError("tenant sandbox config network.e2b_host_rules.headers must map strings to strings")
    return E2BHostRule(_mapping_string(value, "host"), dict(headers))


def _put_nonempty(target: dict[str, Any], key: str, value: Any) -> None:
    if value not in (None, "", 0, 0.0, False, [], {}):
        target[key] = value


def _string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise TypeError(f"tenant sandbox config {key} must be a string")
    return value


def _integer(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key, 0)
    if type(value) is not int:
        raise TypeError(f"tenant sandbox config {key} must be an integer")
    return value


def _boolean(payload: Mapping[str, Any], key: str) -> bool:
    value = payload.get(key, False)
    if type(value) is not bool:
        raise TypeError(f"tenant sandbox config {key} must be a boolean")
    return value


def _mapping_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key, "")
    if not isinstance(value, str):
        raise TypeError(f"tenant sandbox config field {key} must be a string")
    return value


def _mapping_bool(payload: Mapping[str, Any], key: str) -> bool:
    value = payload.get(key, False)
    if type(value) is not bool:
        raise TypeError(f"tenant sandbox config field {key} must be a boolean")
    return value


def _mapping_list(payload: Mapping[str, Any], key: str) -> list[Any]:
    value = payload.get(key, [])
    if not isinstance(value, list):
        raise TypeError(f"tenant sandbox config field {key} must be an array")
    return value


def _mapping_string_list(payload: Mapping[str, Any], key: str) -> list[str]:
    value = _mapping_list(payload, key)
    if any(not isinstance(item, str) for item in value):
        raise TypeError(f"tenant sandbox config field {key} must be a string array")
    return list(value)


def _string_list(payload: Mapping[str, Any], key: str) -> list[str]:
    return _mapping_string_list(payload, key)


def _format_time(value: datetime) -> str:
    normalized = value.astimezone(timezone.utc)
    return normalized.isoformat().replace("+00:00", "Z")


def _parse_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise TypeError("tenant sandbox config skill_image.built_at must be a timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("tenant sandbox config skill_image.built_at is invalid") from exc
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


__all__ = [
    "SANDBOX_ALLOCATION_SESSION",
    "SANDBOX_ALLOCATION_USER",
    "SANDBOX_CONFIG_ID_GLOBAL_DEFAULT",
    "SANDBOX_WORKSPACE_POLICY_CONFIG_NAME",
    "SKILL_ROLLOUT_NEW_SESSION",
    "SKILL_ROLLOUT_NEXT_TURN",
    "CubeSandboxConfig",
    "DockerSandboxConfig",
    "E2BSandboxConfig",
    "SkillImageConfig",
    "TenantSandboxConfig",
    "VolumeMountConfig",
]
