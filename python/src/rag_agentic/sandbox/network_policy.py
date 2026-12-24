"""Tenant sandbox egress rules shared by Cube and E2B providers."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
import ipaddress
import re


DENY_ALL_IPV4 = "0.0.0.0/0"
E2B_MAX_RULE_DOMAINS = 10
E2B_MAX_HEADERS_PER_RULE = 20
E2B_MAX_RULE_DOMAIN_LENGTH = 128
E2B_MAX_HEADER_NAME_LENGTH = 64
E2B_MAX_HEADER_VALUE_LENGTH = 2048
_HTTP_METHODS = {
    "GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "CONNECT", "OPTIONS", "TRACE"
}
_CUBE_AUDIT_LEVELS = {"", "none", "metadata", "full"}
_HTTP_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


@dataclass(slots=True)
class CubeHeaderInject:
    header: str = ""
    secret: str = ""
    format: str = ""


@dataclass(slots=True)
class CubeEgressRule:
    name: str = ""
    scheme: str = ""
    sni: str = ""
    host: str = ""
    methods: list[str] = field(default_factory=list)
    path: str = ""
    deny: bool = False
    audit: str = ""
    inject: list[CubeHeaderInject] = field(default_factory=list)


@dataclass(slots=True)
class E2BHostRule:
    host: str = ""
    headers: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class SandboxNetworkPolicy:
    deny_egress_by_default: bool = False
    allow_public_inbound: bool = False
    allow_out: list[str] = field(default_factory=list)
    deny_out: list[str] = field(default_factory=list)
    cube_rules: list[CubeEgressRule] = field(default_factory=list)
    e2b_host_rules: list[E2BHostRule] = field(default_factory=list)

    def clone_with_secrets(self, transform):
        clone = deepcopy(self)
        for rule in clone.cube_rules:
            for injection in rule.inject:
                injection.secret = transform(injection.secret)
        for rule in clone.e2b_host_rules:
            rule.headers = {name: transform(value) for name, value in rule.headers.items()}
        return clone


@dataclass(slots=True)
class TenantSandboxConfig:
    sandbox_type: str = ""
    network: SandboxNetworkPolicy | None = None


class SandboxNetworkPolicyValidationError(ValueError):
    """The saved policy is invalid or has misleading provider semantics."""


class _TargetKind(Enum):
    IP = "ip"
    DOMAIN = "domain"


def validate_sandbox_network_policy(config: TenantSandboxConfig | None) -> None:
    if config is None or config.network is None:
        return
    policy = config.network
    backend = config.sandbox_type.strip().lower()

    if backend == "docker" and (
        policy.allow_out or policy.deny_out or policy.cube_rules or policy.e2b_host_rules
    ):
        raise SandboxNetworkPolicyValidationError(
            "docker 后端只能整体开关出网，无法按 IP、域名或 HTTP 规则放行；"
            "请清空放行/拒绝列表，或改用 cube / e2b 后端"
        )

    allow_keys: dict[str, str] = {}
    has_domain_allow = False
    for target in policy.allow_out:
        kind, key = _classify_network_target(target, allow_wildcard=True, field="allow_out")
        if key in allow_keys:
            raise SandboxNetworkPolicyValidationError(
                f"allow_out 中 {allow_keys[key]!r} 与 {target!r} 是同一个目标，请只保留一条"
            )
        allow_keys[key] = target
        has_domain_allow = has_domain_allow or kind is _TargetKind.DOMAIN

    deny_keys: dict[str, str] = {}
    denies_everything = policy.deny_egress_by_default
    for target in policy.deny_out:
        kind, key = _classify_network_target(target, allow_wildcard=False, field="deny_out")
        if kind is _TargetKind.DOMAIN:
            raise SandboxNetworkPolicyValidationError(
                f"deny_out 不支持域名（{target!r}）：拒绝判定只按目的 IP 匹配。"
                "如需只放行少数域名，请启用「默认拒绝」并把它们写进 allow_out"
            )
        if key in deny_keys:
            raise SandboxNetworkPolicyValidationError(
                f"deny_out 中 {deny_keys[key]!r} 与 {target!r} 是同一个目标，请只保留一条"
            )
        deny_keys[key] = target
        denies_everything = denies_everything or key == DENY_ALL_IPV4

    if has_domain_allow and not denies_everything:
        raise SandboxNetworkPolicyValidationError(
            "allow_out 里有域名时必须同时兜底拒绝其余流量：启用「默认拒绝」，"
            "或在 deny_out 中加入 0.0.0.0/0。否则未经 DNS 学习的目的 IP 仍会默认放行，白名单形同虚设"
        )

    _validate_cube_rules(policy.cube_rules)
    _validate_e2b_rules(policy.e2b_host_rules, allow_keys)


def deny_out_covers_all_ipv4(deny_out: list[str] | None) -> bool:
    for target in deny_out or []:
        try:
            kind, key = _classify_network_target(target, allow_wildcard=False, field="deny_out")
        except SandboxNetworkPolicyValidationError:
            continue
        if kind is _TargetKind.IP and key == DENY_ALL_IPV4:
            return True
    return False


def canonicalize_deny_out(deny_out: list[str] | None) -> list[str] | None:
    if deny_out is None:
        return None
    result = []
    for target in deny_out:
        try:
            kind, key = _classify_network_target(target, allow_wildcard=False, field="deny_out")
        except SandboxNetworkPolicyValidationError:
            result.append(target)
            continue
        result.append(DENY_ALL_IPV4 if kind is _TargetKind.IP and key == DENY_ALL_IPV4 else target)
    return result


def _classify_network_target(
    target: str, *, allow_wildcard: bool, field: str
) -> tuple[_TargetKind, str]:
    value = target.strip()
    try:
        if not value:
            raise ValueError("不能为空")
        if " " in value or "\t" in value:
            raise ValueError("不能包含空格")
        try:
            address = ipaddress.ip_address(value)
        except ValueError:
            address = None
        if address is not None:
            if address.version != 4:
                address = address.ipv4_mapped
                if address is None:
                    raise ValueError("暂不支持 IPv6")
            return _TargetKind.IP, f"{address.compressed}/32"
        try:
            network = ipaddress.ip_network(value, strict=False)
        except ValueError:
            network = None
        if network is not None:
            if network.version != 4:
                raise ValueError("暂不支持 IPv6 CIDR")
            return _TargetKind.IP, network.with_prefixlen
        return _classify_domain(value, allow_wildcard)
    except ValueError as exc:
        raise SandboxNetworkPolicyValidationError(f"{field} {target!r}: {exc}") from exc


def _classify_domain(value: str, allow_wildcard: bool) -> tuple[_TargetKind, str]:
    domain = value.lower().removesuffix(".")
    if ":" in domain:
        raise ValueError("不能带端口")
    wildcard = False
    if domain.startswith("*."):
        if not allow_wildcard:
            raise ValueError("此处不支持通配域名")
        wildcard = True
        domain = domain[2:]
    if domain and all(char in "0123456789." for char in domain):
        raise ValueError("不是合法 IPv4 地址")
    if not domain or "*" in domain:
        raise ValueError("通配符只能是单层前缀，例如 *.example.com")
    if domain.startswith(".") or domain.endswith(".") or ".." in domain:
        raise ValueError("不是合法域名")
    labels = domain.split(".")
    if len(labels) < 2:
        raise ValueError("不是合法域名")
    for label in labels:
        if not label or len(label.encode("utf-8")) > 63:
            raise ValueError("不是合法域名")
        if not label[0].isalnum() or not label[-1].isalnum():
            raise ValueError("不是合法域名")
        if any(not (char.isascii() and (char.isalnum() or char == "-")) for char in label):
            raise ValueError("不是合法域名")
    return _TargetKind.DOMAIN, ("*." if wildcard else "") + domain


def _validate_cube_rules(rules: list[CubeEgressRule]) -> None:
    names: set[str] = set()
    for rule in rules:
        name = rule.name.strip()
        if not name:
            raise SandboxNetworkPolicyValidationError(
                "每条 Cube HTTP 规则都需要 name，用于审计与模板合并"
            )
        if name in names:
            raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 name {name!r} 重复")
        names.add(name)
        if not rule.host.strip() and not rule.sni.strip():
            raise SandboxNetworkPolicyValidationError(
                f"cube HTTP 规则 {name!r} 必须填 host 或 sni：网络层只从这两个字段提取放行目标，"
                "只写 method / path 的规则永远到不了 CubeEgress"
            )
        host = rule.host.strip()
        if host:
            _classify_network_target(_host_without_port(host), allow_wildcard=True, field=f"cube HTTP 规则 {name!r} 的 host {rule.host!r}")
        sni = rule.sni.strip()
        if sni:
            kind, _ = _classify_network_target(sni, allow_wildcard=True, field=f"cube HTTP 规则 {name!r} 的 sni {rule.sni!r}")
            if kind is not _TargetKind.DOMAIN:
                raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的 sni 只能是域名，不能是 IP")
        if rule.scheme.strip().lower() not in {"", "http", "https"}:
            raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的 scheme 只能是 http 或 https")
        if rule.audit.strip().lower() not in _CUBE_AUDIT_LEVELS:
            raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的 audit 只能是 none、metadata 或 full")
        for method in rule.methods:
            if method.strip().upper() not in _HTTP_METHODS:
                raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的 method {method!r} 不是标准 HTTP 方法")
        headers: set[str] = set()
        for injection in rule.inject:
            header = injection.header.strip()
            if not header:
                raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的注入 header 名不能为空")
            _validate_header_name(header, f"规则 {name!r} 的注入 header 名 {header!r}")
            if header in headers:
                raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 的注入 header 名 {header!r} 重复")
            headers.add(header)
            _validate_header_value(injection.secret, f"规则 {name!r} 的注入 header {header!r} 的值")
            _validate_header_value(injection.format, f"规则 {name!r} 的注入 header {header!r} 的 format")
            if rule.deny and injection.secret:
                raise SandboxNetworkPolicyValidationError(f"cube HTTP 规则 {name!r} 是拒绝规则，注入 header 不会生效")


def _host_without_port(host: str) -> str:
    if host.startswith("[") and "]" in host:
        end = host.index("]")
        if host[end + 1 :].startswith(":"):
            return host[1:end]
    if host.count(":") == 1:
        return host.rsplit(":", 1)[0]
    return host


def _validate_e2b_rules(rules: list[E2BHostRule], allow_keys: dict[str, str]) -> None:
    if len(rules) > E2B_MAX_RULE_DOMAINS:
        raise SandboxNetworkPolicyValidationError(f"e2b 每个沙箱最多 {E2B_MAX_RULE_DOMAINS} 个 host 规则域名")
    seen: set[str] = set()
    for rule in rules:
        host = rule.host.strip()
        if not host:
            raise SandboxNetworkPolicyValidationError("e2b host 规则的 host 不能为空")
        if len(host.encode("utf-8")) > E2B_MAX_RULE_DOMAIN_LENGTH:
            raise SandboxNetworkPolicyValidationError(f"e2b host 规则的 host {host!r} 超过 {E2B_MAX_RULE_DOMAIN_LENGTH} 字符")
        kind, key = _classify_network_target(host, allow_wildcard=True, field=f"e2b host 规则的 host {host!r}")
        if kind is not _TargetKind.DOMAIN:
            raise SandboxNetworkPolicyValidationError(f"e2b host 规则的 host {host!r} 只能是域名")
        if key in seen:
            raise SandboxNetworkPolicyValidationError(f"e2b host 规则 {host!r} 重复：每个域名只能有一条规则")
        seen.add(key)
        if not _allow_list_covers(allow_keys, key):
            raise SandboxNetworkPolicyValidationError(
                f"e2b host 规则的 host {host!r} 必须同时出现在 allow_out 中：规则本身只做 header 注入，不授权出网"
            )
        if len(rule.headers) > E2B_MAX_HEADERS_PER_RULE:
            raise SandboxNetworkPolicyValidationError(f"e2b host 规则 {host!r} 最多 {E2B_MAX_HEADERS_PER_RULE} 个 header")
        for name, value in rule.headers.items():
            if not name.strip():
                raise SandboxNetworkPolicyValidationError(f"e2b host 规则 {host!r} 的 header 名不能为空")
            _validate_header_name(name, f"host 规则 {host!r} 的 header 名 {name!r}")
            if len(name.encode("utf-8")) > E2B_MAX_HEADER_NAME_LENGTH:
                raise SandboxNetworkPolicyValidationError(f"e2b host 规则 {host!r} 的 header 名超过 {E2B_MAX_HEADER_NAME_LENGTH} 字符")
            _validate_header_value(value, f"host 规则 {host!r} 的 header {name!r} 的值")
            if len(value.encode("utf-8")) > E2B_MAX_HEADER_VALUE_LENGTH:
                raise SandboxNetworkPolicyValidationError(f"e2b host 规则 {host!r} 的 header 值超过 {E2B_MAX_HEADER_VALUE_LENGTH} 字符")


def _allow_list_covers(allow_keys: dict[str, str], host: str) -> bool:
    if host in allow_keys:
        return True
    for key in allow_keys:
        if key.startswith("*.") and host.endswith("." + key[2:]):
            return True
    return False


def _validate_header_name(name: str, context: str) -> None:
    if not name:
        raise SandboxNetworkPolicyValidationError(f"{context}: 不能为空")
    if _HTTP_TOKEN.fullmatch(name) is None:
        raise SandboxNetworkPolicyValidationError(f"{context}: 不是合法 HTTP header 名")


def _validate_header_value(value: str, context: str) -> None:
    if any(char in value for char in "\r\n\x00"):
        raise SandboxNetworkPolicyValidationError(f"{context}: 不能包含换行或 NUL")


__all__ = [
    "DENY_ALL_IPV4",
    "E2B_MAX_HEADERS_PER_RULE",
    "E2B_MAX_HEADER_NAME_LENGTH",
    "E2B_MAX_HEADER_VALUE_LENGTH",
    "E2B_MAX_RULE_DOMAINS",
    "E2B_MAX_RULE_DOMAIN_LENGTH",
    "CubeEgressRule",
    "CubeHeaderInject",
    "E2BHostRule",
    "SandboxNetworkPolicy",
    "SandboxNetworkPolicyValidationError",
    "TenantSandboxConfig",
    "canonicalize_deny_out",
    "deny_out_covers_all_ipv4",
    "validate_sandbox_network_policy",
]
