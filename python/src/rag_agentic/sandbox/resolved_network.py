"""Provider-neutral network policy resolved from a tenant sandbox config.

Ported from ``internal/sandbox/tenant_config.go``. Stored policy is kept in
the admin-facing model; this module creates the explicit provider-facing form.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_agentic.sandbox.network_policy import (
    DENY_ALL_IPV4,
    SandboxNetworkPolicy,
    canonicalize_deny_out,
    deny_out_covers_all_ipv4,
)


@dataclass(slots=True)
class RemoteHeaderInject:
    header: str = ""
    secret: str = ""
    format: str = ""


@dataclass(slots=True)
class RemoteCubeEgressRule:
    name: str = ""
    scheme: str = ""
    sni: str = ""
    host: str = ""
    methods: list[str] = field(default_factory=list)
    path: str = ""
    allow: bool = False
    audit: str = ""
    inject: list[RemoteHeaderInject] = field(default_factory=list)


@dataclass(slots=True)
class RemoteE2BHostRule:
    host: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class RemoteNetworkPolicy:
    allow_internet_access: bool | None = None
    allow_public_traffic: bool | None = None
    allow_out: list[str] = field(default_factory=list)
    deny_out: list[str] = field(default_factory=list)
    cube_rules: list[RemoteCubeEgressRule] = field(default_factory=list)
    e2b_host_rules: list[RemoteE2BHostRule] = field(default_factory=list)

    def denies_egress_by_default(self) -> bool:
        return self.allow_internet_access is False or deny_out_covers_all_ipv4(self.deny_out)


@dataclass(slots=True)
class DockerNetworkPolicyTarget:
    """Small structural target for applying Docker's whole-network switch."""
    docker_network_mode: str
    network: RemoteNetworkPolicy


def resolve_network_policy(stored: SandboxNetworkPolicy | None) -> RemoteNetworkPolicy:
    """Resolve stored policy to explicit outbound/inbound provider settings."""
    result = RemoteNetworkPolicy(
        allow_internet_access=not stored.deny_egress_by_default if stored else True,
        allow_public_traffic=False,
    )
    if stored is None:
        return result

    result.allow_out = list(stored.allow_out)
    result.deny_out = canonicalize_deny_out(stored.deny_out) or []
    if stored.deny_egress_by_default and not deny_out_covers_all_ipv4(result.deny_out):
        result.deny_out.append(DENY_ALL_IPV4)

    result.cube_rules = [
        RemoteCubeEgressRule(
            name=rule.name,
            scheme=rule.scheme,
            sni=rule.sni,
            host=rule.host,
            methods=list(rule.methods),
            path=rule.path,
            allow=not rule.deny,
            audit=rule.audit,
            inject=[
                RemoteHeaderInject(header=item.header, secret=item.secret, format=item.format)
                for item in rule.inject
            ],
        )
        for rule in stored.cube_rules
    ]
    result.e2b_host_rules = [
        RemoteE2BHostRule(host=rule.host, headers=dict(rule.headers))
        for rule in stored.e2b_host_rules
    ]
    return result


def resolved_deny_out_removed(
    before: SandboxNetworkPolicy | None,
    next_policy: SandboxNetworkPolicy | None,
) -> bool:
    """Return whether an update removes any resolved deny entry."""
    previous = resolve_network_policy(before).deny_out
    if not previous:
        return False
    current = {
        entry.strip().lower()
        for entry in resolve_network_policy(next_policy).deny_out
        if entry.strip()
    }
    return any(entry.strip() and entry.strip().lower() not in current for entry in previous)


def apply_docker_network_policy(target: DockerNetworkPolicyTarget | None) -> None:
    """Map Docker ``network_mode=none`` onto the shared deny-egress switch."""
    if target is not None and target.docker_network_mode.strip().lower() == "none":
        target.network.allow_internet_access = False


__all__ = [
    "DockerNetworkPolicyTarget",
    "RemoteCubeEgressRule",
    "RemoteE2BHostRule",
    "RemoteHeaderInject",
    "RemoteNetworkPolicy",
    "apply_docker_network_policy",
    "resolve_network_policy",
    "resolved_deny_out_removed",
]
