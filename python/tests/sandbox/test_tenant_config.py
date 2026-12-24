from datetime import datetime, timezone

import pytest

from rag_agentic.sandbox.network_policy import (
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
)
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    DockerSandboxConfig,
    E2BSandboxConfig,
    SANDBOX_ALLOCATION_USER,
    SKILL_ROLLOUT_NEW_SESSION,
    SkillImageConfig,
    TenantSandboxConfig,
    VolumeMountConfig,
)


def test_tenant_sandbox_config_json_round_trip_preserves_nested_contract():
    config = TenantSandboxConfig(
        sandbox_type="e2b",
        default_timeout_sec=240,
        terminal_idle_disconnect_sec=900,
        desktop_enabled=True,
        allow_private_endpoints=True,
        env_vars={"HF_TOKEN": "token"},
        volume_mount=VolumeMountConfig(
            enabled=True,
            mount_path="/workspace/skills",
            provider="e2b",
            volume_id="vol-1",
        ),
        skill_image=SkillImageConfig(
            snapshot_id="snap-2",
            generation=2,
            built_at=datetime(2026, 12, 1, 2, 3, 4, tzinfo=timezone.utc),
            base_template_id="base-1",
            owner_fingerprint="fingerprint",
        ),
        skill_rollout="next_turn",
        allocation_mode="user",
        user_sandbox_empty_retention_days=14,
        network=SandboxNetworkPolicy(
            deny_egress_by_default=True,
            allow_out=["api.example.com"],
            cube_rules=[
                CubeEgressRule(
                    name="api",
                    scheme="https",
                    sni="api.example.com",
                    inject=[CubeHeaderInject("Authorization", "secret", "Bearer ${SECRET}")],
                )
            ],
            e2b_host_rules=[E2BHostRule("api.example.com", {"X-Key": "value"})],
        ),
        cube=CubeSandboxConfig(api_url="https://cube.invalid", dns_servers=["1.1.1.1"]),
        e2b=E2BSandboxConfig(api_key="e2b-secret", template_id="template"),
        docker=DockerSandboxConfig(image="python:3.13", cpu_limit=1.5, memory_limit_mb=2048),
    )

    restored = TenantSandboxConfig.from_json_dict(config.to_json_dict())

    assert restored == config


def test_json_shape_omits_zero_fields_but_keeps_volume_enabled():
    config = TenantSandboxConfig(volume_mount=VolumeMountConfig())

    assert config.to_json_dict() == {"volume_mount": {"enabled": False}}
    restored = TenantSandboxConfig.from_json_dict({})
    assert restored.to_json_dict() == {}
    assert restored.env_vars is None
    assert TenantSandboxConfig.from_json_dict({"env_vars": {}}).env_vars == {}


def test_skill_rollout_and_user_allocation_control_rebuild_behavior():
    assert TenantSandboxConfig().rebuilds_existing_on_skill_change()
    assert not TenantSandboxConfig(skill_rollout=SKILL_ROLLOUT_NEW_SESSION).rebuilds_existing_on_skill_change()
    assert not TenantSandboxConfig(allocation_mode=SANDBOX_ALLOCATION_USER).rebuilds_existing_on_skill_change()
    assert not TenantSandboxConfig(allocation_mode=" user ").rebuilds_existing_on_skill_change()
    assert TenantSandboxConfig(allocation_mode=" USER ").rebuilds_existing_on_skill_change()


@pytest.mark.parametrize(
    "payload",
    [
        {"desktop_enabled": 1},
        {"default_timeout_sec": 1.5},
        {"env_vars": {"TOKEN": 1}},
        {"network": {"allow_out": "api.example.com"}},
        {"cube": {"dns_servers": ["1.1.1.1", 1]}},
        {"skill_image": {"built_at": "not-a-timestamp"}},
    ],
)
def test_config_parser_rejects_wrong_json_types(payload):
    with pytest.raises((TypeError, ValueError)):
        TenantSandboxConfig.from_json_dict(payload)
