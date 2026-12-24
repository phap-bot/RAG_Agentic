from rag_agentic.sandbox.network_policy import (
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
)
from rag_agentic.sandbox.resolved_network import (
    DockerNetworkPolicyTarget,
    RemoteNetworkPolicy,
    apply_docker_network_policy,
    resolve_network_policy,
    resolved_deny_out_removed,
)


def test_nil_policy_is_explicitly_egress_open_and_inbound_closed():
    resolved = resolve_network_policy(None)
    assert resolved.allow_internet_access is True
    assert resolved.allow_public_traffic is False


def test_resolve_policy_inverts_flags_and_copies_provider_rules():
    stored = SandboxNetworkPolicy(
        deny_egress_by_default=True,
        allow_public_inbound=True,
        allow_out=["*.example.com"],
        deny_out=["1.2.3.4/0"],
        cube_rules=[
            CubeEgressRule(
                name="api",
                scheme="https",
                host="api.example.com",
                methods=["GET"],
                deny=True,
                inject=[CubeHeaderInject(header="X-Key", secret="secret", format="raw")],
            )
        ],
        e2b_host_rules=[E2BHostRule(host="api.example.com", headers={"X-Key": "secret"})],
    )

    resolved = resolve_network_policy(stored)

    assert resolved.allow_internet_access is False
    assert resolved.allow_public_traffic is False
    assert resolved.allow_out == ["*.example.com"]
    assert resolved.deny_out == ["0.0.0.0/0"]
    assert resolved.cube_rules[0].allow is False
    assert resolved.cube_rules[0].methods == ["GET"]
    assert resolved.cube_rules[0].inject[0].secret == "secret"
    assert resolved.e2b_host_rules[0].headers == {"X-Key": "secret"}

    # Resolution returns independent collections; provider mutation cannot
    # mutate the persisted tenant configuration.
    resolved.allow_out.append("other.example")
    resolved.cube_rules[0].methods.append("POST")
    resolved.e2b_host_rules[0].headers["X-Key"] = "changed"
    assert stored.allow_out == ["*.example.com"]
    assert stored.cube_rules[0].methods == ["GET"]
    assert stored.e2b_host_rules[0].headers == {"X-Key": "secret"}


def test_materializes_deny_all_only_when_default_deny_is_enabled():
    resolved = resolve_network_policy(
        SandboxNetworkPolicy(deny_egress_by_default=True, allow_out=["api.example.com"])
    )
    assert resolved.deny_out == ["0.0.0.0/0"]
    assert resolved.denies_egress_by_default()

    open_policy = resolve_network_policy(SandboxNetworkPolicy(deny_out=["169.254.169.254/32"]))
    assert open_policy.deny_out == ["169.254.169.254/32"]
    assert not open_policy.denies_egress_by_default()


def test_existing_noncanonical_deny_all_is_canonicalized_without_duplication():
    for entry in ("0.0.0.0/0", " 0.0.0.0/0 ", "1.2.3.4/0"):
        resolved = resolve_network_policy(
            SandboxNetworkPolicy(deny_egress_by_default=True, deny_out=[entry])
        )
        assert resolved.deny_out == ["0.0.0.0/0"]


def test_allow_out_allows_egress_when_default_is_open():
    resolved = resolve_network_policy(SandboxNetworkPolicy(allow_out=["*.example.com"]))
    assert resolved.allow_internet_access is True
    assert resolved.deny_out == []


def test_resolved_deny_out_removed_includes_materialized_default_deny():
    assert resolved_deny_out_removed(
        SandboxNetworkPolicy(deny_egress_by_default=True),
        SandboxNetworkPolicy(),
    )
    assert resolved_deny_out_removed(
        SandboxNetworkPolicy(deny_out=["192.0.2.1/0"]),
        None,
    )
    assert not resolved_deny_out_removed(
        SandboxNetworkPolicy(deny_out=["10.0.0.0/8"]),
        SandboxNetworkPolicy(deny_out=["10.0.0.0/8", "192.168.0.0/16"]),
    )
    assert not resolved_deny_out_removed(None, SandboxNetworkPolicy(deny_egress_by_default=True))


def test_docker_none_switches_network_policy_to_deny_egress():
    target = DockerNetworkPolicyTarget(" none ", RemoteNetworkPolicy(allow_internet_access=True))
    apply_docker_network_policy(target)
    assert target.network.allow_internet_access is False

    bridge = DockerNetworkPolicyTarget("bridge", RemoteNetworkPolicy(allow_internet_access=True))
    apply_docker_network_policy(bridge)
    assert bridge.network.allow_internet_access is True
    apply_docker_network_policy(None)
