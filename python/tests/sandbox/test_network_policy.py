import pytest

from rag_agentic.sandbox.network_policy import (
    DENY_ALL_IPV4,
    E2B_MAX_HEADERS_PER_RULE,
    E2B_MAX_HEADER_NAME_LENGTH,
    E2B_MAX_HEADER_VALUE_LENGTH,
    E2B_MAX_RULE_DOMAINS,
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
    SandboxNetworkPolicyValidationError,
    canonicalize_deny_out,
    deny_out_covers_all_ipv4,
    validate_sandbox_network_policy,
)
from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


def validate(network, sandbox_type="cube"):
    validate_sandbox_network_policy(
        TenantSandboxConfig(sandbox_type=sandbox_type, network=network)
    )


def test_policy_defaults_and_secret_clone_are_isolated():
    assert validate_sandbox_network_policy(None) is None
    policy = SandboxNetworkPolicy(
        deny_egress_by_default=True,
        allow_out=["api.example.com"],
        cube_rules=[
            CubeEgressRule(
                name="api",
                sni="api.example.com",
                inject=[CubeHeaderInject("Authorization", "secret", "Bearer ${SECRET}")],
            )
        ],
        e2b_host_rules=[E2BHostRule("api.example.com", {"X-Key": "token"})],
    )

    copied = policy.clone_with_secrets(lambda value: "masked:" + value)

    assert copied.cube_rules[0].inject[0].secret == "masked:secret"
    assert copied.e2b_host_rules[0].headers["X-Key"] == "masked:token"
    assert copied.cube_rules[0].inject[0].format == "Bearer ${SECRET}"
    assert policy.cube_rules[0].inject[0].secret == "secret"
    copied.allow_out[0] = "changed.example.com"
    assert policy.allow_out == ["api.example.com"]


def test_domain_allow_requires_deny_all_and_ip_allow_does_not():
    with pytest.raises(SandboxNetworkPolicyValidationError, match="0.0.0.0/0"):
        validate(SandboxNetworkPolicy(allow_out=["api.example.com"]))

    validate(
        SandboxNetworkPolicy(
            allow_out=["api.example.com"], deny_out=["1.2.3.4/0"]
        )
    )
    validate(SandboxNetworkPolicy(allow_out=["192.0.2.8", "198.51.100.0/24"]))


def test_targets_are_normalized_for_duplicate_and_deny_all_checks():
    with pytest.raises(SandboxNetworkPolicyValidationError, match="同一个目标"):
        validate(SandboxNetworkPolicy(allow_out=["198.51.100.1", "198.51.100.1/32"]))
    with pytest.raises(SandboxNetworkPolicyValidationError, match="同一个目标"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=["API.Example.com.", "api.example.com"],
            )
        )

    assert deny_out_covers_all_ipv4(["1.2.3.4/0"])
    assert deny_out_covers_all_ipv4([" 0.0.0.0/0 "])
    assert not deny_out_covers_all_ipv4(["0.0.0.0", "not a cidr"])
    assert canonicalize_deny_out(["1.2.3.4/0", "10.0.0.0/8"]) == [
        DENY_ALL_IPV4,
        "10.0.0.0/8",
    ]
    assert canonicalize_deny_out(None) is None
    assert canonicalize_deny_out([]) == []
    validate(SandboxNetworkPolicy(allow_out=["::ffff:192.0.2.1"]))


@pytest.mark.parametrize(
    "target",
    ["*", ".example.com", "*.*.example.com", "api.*.example.com", "example.com:443", "999.999.999.999", "", "2001:db8::1", "2001:db8::/64"],
)
def test_rejects_invalid_network_targets(target):
    with pytest.raises(SandboxNetworkPolicyValidationError):
        validate(SandboxNetworkPolicy(deny_egress_by_default=True, allow_out=[target]))


def test_deny_out_rejects_domains_and_docker_only_allows_coarse_switch():
    with pytest.raises(SandboxNetworkPolicyValidationError, match="deny_out"):
        validate(SandboxNetworkPolicy(deny_out=["api.example.com"]))
    with pytest.raises(SandboxNetworkPolicyValidationError, match="docker"):
        validate(SandboxNetworkPolicy(allow_out=["192.0.2.1"]), "docker")
    validate(SandboxNetworkPolicy(deny_egress_by_default=True), "docker")


def test_cube_rules_validate_match_provider_fields_and_injected_headers():
    validate(
        SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="api",
                    scheme="https",
                    sni="api.example.com",
                    methods=["get", "POST"],
                    inject=[CubeHeaderInject("Authorization", "token", "Bearer ${SECRET}")],
                )
            ]
        )
    )
    bad_rules = [
        (CubeEgressRule(sni="api.example.com"), "name"),
        (CubeEgressRule(name="api", path="/v1/*"), "host"),
        (CubeEgressRule(name="api", sni="api.example.com", scheme="ftp"), "scheme"),
        (CubeEgressRule(name="api", sni="api.example.com", audit="verbose"), "audit"),
        (CubeEgressRule(name="api", sni="api.example.com", methods=["FETCH"]), "method"),
        (
            CubeEgressRule(
                name="api",
                sni="api.example.com",
                inject=[CubeHeaderInject("X-Key\r\nX-Evil", "token")],
            ),
            "header 名",
        ),
        (
            CubeEgressRule(
                name="api",
                sni="api.example.com",
                inject=[CubeHeaderInject("Authorization", "token\r\nX-Evil: 1")],
            ),
            "换行",
        ),
    ]
    for rule, message in bad_rules:
        with pytest.raises(SandboxNetworkPolicyValidationError, match=message):
            validate(SandboxNetworkPolicy(cube_rules=[rule]))

    validate(
        SandboxNetworkPolicy(
            cube_rules=[CubeEgressRule(name="port", host="api.example.com:443")]
        )
    )
    with pytest.raises(SandboxNetworkPolicyValidationError, match="sni 只能是域名"):
        validate(
            SandboxNetworkPolicy(
                cube_rules=[CubeEgressRule(name="ip-sni", sni="192.0.2.1")]
            )
        )
    with pytest.raises(SandboxNetworkPolicyValidationError, match="拒绝规则"):
        validate(
            SandboxNetworkPolicy(
                cube_rules=[
                    CubeEgressRule(
                        name="deny",
                        sni="api.example.com",
                        deny=True,
                        inject=[CubeHeaderInject("Authorization", "secret")],
                    )
                ]
            )
        )


def test_cube_rule_names_and_injected_headers_are_unique():
    with pytest.raises(SandboxNetworkPolicyValidationError, match="重复"):
        validate(
            SandboxNetworkPolicy(
                cube_rules=[
                    CubeEgressRule(name="api", sni="a.example.com"),
                    CubeEgressRule(name="api", sni="b.example.com"),
                ]
            )
        )
    with pytest.raises(SandboxNetworkPolicyValidationError, match="Authorization"):
        validate(
            SandboxNetworkPolicy(
                cube_rules=[
                    CubeEgressRule(
                        name="api",
                        sni="api.example.com",
                        inject=[
                            CubeHeaderInject("Authorization", "one"),
                            CubeHeaderInject("Authorization", "two"),
                        ],
                    )
                ]
            )
        )


def test_e2b_host_rules_require_matching_allow_and_wildcards_cover_subdomains():
    rule = E2BHostRule("api.example.com", {"X-Key": "token"})
    with pytest.raises(SandboxNetworkPolicyValidationError, match="allow_out"):
        validate(SandboxNetworkPolicy(deny_egress_by_default=True, e2b_host_rules=[rule]), "e2b")

    validate(
        SandboxNetworkPolicy(
            deny_egress_by_default=True,
            allow_out=["*.example.com"],
            e2b_host_rules=[rule],
        ),
        "e2b",
    )
    for host in ("example.com", "evilexample.com"):
        with pytest.raises(SandboxNetworkPolicyValidationError, match="allow_out"):
            validate(
                SandboxNetworkPolicy(
                    deny_egress_by_default=True,
                    allow_out=["*.example.com"],
                    e2b_host_rules=[E2BHostRule(host)],
                ),
                "e2b",
            )


def test_e2b_host_rule_limits_and_header_safety():
    headers = {f"X-Header-{number}": "v" for number in range(E2B_MAX_HEADERS_PER_RULE + 1)}
    with pytest.raises(SandboxNetworkPolicyValidationError, match="最多 20 个 header"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=["api.example.com"],
                e2b_host_rules=[E2BHostRule("api.example.com", headers)],
            ),
            "e2b",
        )
    domains = [f"host{number}.example.com" for number in range(E2B_MAX_RULE_DOMAINS + 1)]
    with pytest.raises(SandboxNetworkPolicyValidationError, match="最多 10"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=domains,
                e2b_host_rules=[E2BHostRule(domain) for domain in domains],
            ),
            "e2b",
        )
    long_name = "h" * (E2B_MAX_HEADER_NAME_LENGTH + 1)
    long_value = "v" * (E2B_MAX_HEADER_VALUE_LENGTH + 1)
    for name, value, message in ((long_name, "v", "header 名超过"), ("X-Key", long_value, "header 值超过")):
        with pytest.raises(SandboxNetworkPolicyValidationError, match=message):
            validate(
                SandboxNetworkPolicy(
                    deny_egress_by_default=True,
                    allow_out=["api.example.com"],
                    e2b_host_rules=[E2BHostRule("api.example.com", {name: value})],
                ),
                "e2b",
            )
    with pytest.raises(SandboxNetworkPolicyValidationError, match="超过 128 字符"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                e2b_host_rules=[E2BHostRule("a" * 63 + "." + "b" * 63 + ".com")],
            ),
            "e2b",
        )
    with pytest.raises(SandboxNetworkPolicyValidationError, match="header 名"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=["api.example.com"],
                e2b_host_rules=[E2BHostRule("api.example.com", {"X-Key\nX-Evil": "v"})],
            ),
            "e2b",
        )


def test_e2b_duplicate_rules_are_rejected():
    with pytest.raises(SandboxNetworkPolicyValidationError, match="重复"):
        validate(
            SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=["api.example.com"],
                e2b_host_rules=[E2BHostRule("api.example.com"), E2BHostRule("API.EXAMPLE.COM.")],
            ),
            "e2b",
        )
