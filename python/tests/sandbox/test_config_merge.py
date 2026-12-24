import pytest

from rag_agentic.sandbox.config_merge import (
    REDACTED_SECRET_PLACEHOLDER,
    SandboxConfigMergeError,
    merge_sandbox_config_for_update,
    sandbox_config_for_response,
)
from rag_agentic.sandbox.network_policy import (
    CubeEgressRule,
    CubeHeaderInject,
    E2BHostRule,
    SandboxNetworkPolicy,
)
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    E2BSandboxConfig,
    SANDBOX_ALLOCATION_SESSION,
    SANDBOX_ALLOCATION_USER,
    SKILL_ROLLOUT_NEW_SESSION,
    SKILL_ROLLOUT_NEXT_TURN,
    SkillImageConfig,
    TenantSandboxConfig,
    VolumeMountConfig,
)


def test_response_masks_secret_fields_without_mutating_config():
    original = TenantSandboxConfig(
        sandbox_type="e2b",
        cube=CubeSandboxConfig(api_url="http://cube", api_key="cube-secret"),
        e2b=E2BSandboxConfig(api_url="https://e2b", api_key="e2b-secret"),
        env_vars={"TOKEN": "env-secret", "EMPTY": ""},
        network=SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="api", inject=[CubeHeaderInject("Authorization", "header-secret")]
                )
            ],
            e2b_host_rules=[E2BHostRule("api.example.com", {"X-Key": "other-secret", "X-Empty": ""})],
        ),
    )

    masked = sandbox_config_for_response(original, True)
    plain = sandbox_config_for_response(original, False)

    assert masked.cube.api_key == REDACTED_SECRET_PLACEHOLDER
    assert masked.e2b.api_key == REDACTED_SECRET_PLACEHOLDER
    assert masked.env_vars == {"TOKEN": REDACTED_SECRET_PLACEHOLDER, "EMPTY": ""}
    assert masked.network.cube_rules[0].inject[0].secret == REDACTED_SECRET_PLACEHOLDER
    assert masked.network.e2b_host_rules[0].headers == {
        "X-Key": REDACTED_SECRET_PLACEHOLDER,
        "X-Empty": "",
    }
    assert masked.e2b.api_url == "https://e2b"
    assert plain.e2b.api_key == "e2b-secret"
    assert original.e2b.api_key == "e2b-secret"
    assert original.network.cube_rules[0].inject[0].secret == "header-secret"
    assert sandbox_config_for_response(None, True) is None


def test_merge_preserves_redacted_keys_and_removes_deleted_env_vars():
    existing = TenantSandboxConfig(
        cube=CubeSandboxConfig(api_key="old-cube"),
        e2b=E2BSandboxConfig(api_key="old-e2b"),
        env_vars={"KEEP": "old-env", "GONE": "old-gone"},
    )
    incoming = TenantSandboxConfig(
        cube=CubeSandboxConfig(api_key="new-cube"),
        e2b=E2BSandboxConfig(api_key=REDACTED_SECRET_PLACEHOLDER),
        env_vars={"KEEP": REDACTED_SECRET_PLACEHOLDER},
    )

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert merged.cube.api_key == "new-cube"
    assert merged.e2b.api_key == "old-e2b"
    assert merged.env_vars == {"KEEP": "old-env"}


def test_merge_preserves_scoped_injected_secrets_and_drops_removed_headers():
    existing = TenantSandboxConfig(
        network=SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="allow-api",
                    host="api.example.com",
                    path="/v1",
                    inject=[
                        CubeHeaderInject("Authorization", "old-auth"),
                        CubeHeaderInject("X-Trace", "old-trace"),
                    ],
                )
            ],
            e2b_host_rules=[
                E2BHostRule("api.example.com", {"X-Key": "old-key", "X-Other": "remove-me"})
            ],
        )
    )
    incoming = TenantSandboxConfig(
        network=SandboxNetworkPolicy(
            allow_public_inbound=True,
            cube_rules=[
                CubeEgressRule(
                    name="allow-api",
                    host="api.example.com",
                    path="/v1",
                    inject=[
                        CubeHeaderInject("Authorization", REDACTED_SECRET_PLACEHOLDER),
                        CubeHeaderInject("X-Trace", "new-trace"),
                    ],
                )
            ],
            e2b_host_rules=[
                E2BHostRule("api.example.com", {"X-Key": REDACTED_SECRET_PLACEHOLDER})
            ],
        )
    )

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert not merged.network.allow_public_inbound
    assert merged.network.cube_rules[0].inject[0].secret == "old-auth"
    assert merged.network.cube_rules[0].inject[1].secret == "new-trace"
    assert merged.network.e2b_host_rules[0].headers == {"X-Key": "old-key"}


def test_merge_matches_header_identity_case_insensitively_but_scope_exactly():
    existing = TenantSandboxConfig(
        network=SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="Allow-API",
                    host="api.example.com",
                    inject=[CubeHeaderInject("Authorization", "cube-secret")],
                )
            ],
            e2b_host_rules=[E2BHostRule("API.example.com", {"X-Key": "e2b-secret"})],
        )
    )
    incoming = TenantSandboxConfig(
        network=SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="allow-api",
                    host="api.example.com",
                    inject=[CubeHeaderInject("authorization", REDACTED_SECRET_PLACEHOLDER)],
                )
            ],
            e2b_host_rules=[
                E2BHostRule(" api.example.com ", {"x-key": REDACTED_SECRET_PLACEHOLDER})
            ],
        )
    )

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert merged.network.cube_rules[0].inject[0].secret == "cube-secret"
    assert merged.network.e2b_host_rules[0].headers["x-key"] == "e2b-secret"

    incoming.network.cube_rules[0].host = "API.example.com"
    with pytest.raises(SandboxConfigMergeError):
        merge_sandbox_config_for_update(incoming, existing)


def test_merge_rejects_redacted_secret_when_destination_changes():
    existing = TenantSandboxConfig(
        sandbox_type="cube",
        allow_private_endpoints=False,
        cube=CubeSandboxConfig(api_url="https://old.example", api_key="cube-key"),
        env_vars={"TOKEN": "env-secret"},
        network=SandboxNetworkPolicy(
            cube_rules=[
                CubeEgressRule(
                    name="api", host="old.example", path="/Case",
                    inject=[CubeHeaderInject("X-Key", "header-secret")],
                )
            ]
        ),
    )
    incoming = sandbox_config_for_response(existing, True)
    incoming.cube.api_url = "https://new.example"

    with pytest.raises(SandboxConfigMergeError):
        merge_sandbox_config_for_update(incoming, existing)

    incoming.cube.api_key = "replacement"
    incoming.env_vars["TOKEN"] = "new-env-secret"
    incoming.network.cube_rules[0].inject[0].secret = "new-header-secret"
    merged = merge_sandbox_config_for_update(incoming, existing)
    assert merged.cube.api_key == "replacement"
    assert merged.env_vars["TOKEN"] == "new-env-secret"
    assert merged.network.cube_rules[0].inject[0].secret == "new-header-secret"


@pytest.mark.parametrize(
    "edit",
    [
        lambda config: setattr(config, "sandbox_type", "e2b"),
        lambda config: setattr(config.cube, "proxy_url", "https://proxy.new"),
        lambda config: setattr(config, "allow_private_endpoints", True),
    ],
)
def test_destination_retargeting_applies_to_inactive_provider_credentials(edit):
    existing = TenantSandboxConfig(
        sandbox_type="cube",
        cube=CubeSandboxConfig(api_url="https://cube", api_key="cube-key"),
        env_vars={"TOKEN": "secret"},
    )
    incoming = sandbox_config_for_response(existing, True)
    edit(incoming)

    with pytest.raises(SandboxConfigMergeError):
        merge_sandbox_config_for_update(incoming, existing)


def test_non_editor_owned_fields_are_copied_from_existing_and_omitted_fields_clear():
    existing = TenantSandboxConfig(
        skill_image=SkillImageConfig(snapshot_id="snap-1", generation=3),
        volume_mount=VolumeMountConfig(enabled=True, volume_id="vol-1"),
        skill_rollout=SKILL_ROLLOUT_NEW_SESSION,
        allocation_mode=SANDBOX_ALLOCATION_USER,
        user_sandbox_empty_retention_days=30,
        network=SandboxNetworkPolicy(deny_egress_by_default=True),
    )
    incoming = TenantSandboxConfig(skill_image=SkillImageConfig(snapshot_id="forged"))

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert merged.skill_image.snapshot_id == "snap-1"
    assert merged.volume_mount.volume_id == "vol-1"
    assert merged.skill_rollout == SKILL_ROLLOUT_NEW_SESSION
    assert merged.allocation_mode == SANDBOX_ALLOCATION_USER
    assert merged.user_sandbox_empty_retention_days == 30
    assert merged.network is None
    merged.skill_image.snapshot_id = "changed"
    assert existing.skill_image.snapshot_id == "snap-1"

    created = merge_sandbox_config_for_update(
        TenantSandboxConfig(skill_image=SkillImageConfig(snapshot_id="forged"), volume_mount=VolumeMountConfig(enabled=True)),
        None,
    )
    assert created.skill_image is None
    assert created.volume_mount is None


def test_merge_keeps_explicit_rollout_allocation_and_retention_changes():
    existing = TenantSandboxConfig(
        skill_rollout=SKILL_ROLLOUT_NEW_SESSION,
        allocation_mode=SANDBOX_ALLOCATION_USER,
        user_sandbox_empty_retention_days=30,
    )
    incoming = TenantSandboxConfig(
        skill_rollout=SKILL_ROLLOUT_NEXT_TURN,
        allocation_mode=SANDBOX_ALLOCATION_SESSION,
        user_sandbox_empty_retention_days=7,
    )

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert merged.skill_rollout == SKILL_ROLLOUT_NEXT_TURN
    assert merged.allocation_mode == SANDBOX_ALLOCATION_SESSION
    assert merged.user_sandbox_empty_retention_days == 7


def test_merge_does_not_mutate_inputs_and_errors_without_matching_secret():
    existing = TenantSandboxConfig(e2b=E2BSandboxConfig(api_key="stored"))
    incoming = TenantSandboxConfig(e2b=E2BSandboxConfig(api_key=REDACTED_SECRET_PLACEHOLDER))

    merged = merge_sandbox_config_for_update(incoming, existing)

    assert merged.e2b.api_key == "stored"
    assert incoming.e2b.api_key == REDACTED_SECRET_PLACEHOLDER
    assert existing.e2b.api_key == "stored"
    with pytest.raises(SandboxConfigMergeError):
        merge_sandbox_config_for_update(incoming, None)
    assert merge_sandbox_config_for_update(None, existing) is None
