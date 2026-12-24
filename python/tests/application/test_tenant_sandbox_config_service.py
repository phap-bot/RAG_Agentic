from __future__ import annotations

import pytest

from rag_agentic.application.tenant_sandbox_config_service import (
    DockerSandboxDisabledError,
    SandboxConfigBadRequestError,
    sanitize_sandbox_config,
)
from rag_agentic.sandbox.config_merge import REDACTED_SECRET_PLACEHOLDER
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
    SkillImageConfig,
    TenantSandboxConfig,
)
from rag_agentic.sandbox.outbound_url_policy import UnsafeOutboundURLError
from rag_agentic.sandbox.config_validation import (
    IncompleteSandboxConfigError,
    SandboxConfigValidationError,
)


def complete_e2b(**kwargs):
    return TenantSandboxConfig(
        sandbox_type="e2b",
        e2b=E2BSandboxConfig(api_key="key", template_id="template"),
        **kwargs,
    )


def test_nil_payload_returns_nil_and_complete_public_config_is_preserved():
    assert sanitize_sandbox_config(None, None) is None
    incoming = complete_e2b()
    result = sanitize_sandbox_config(incoming, None, aes_key_provider=lambda: b"k" * 32)
    assert result == incoming


def test_merge_restores_redacted_provider_key_and_existing_skill_image():
    existing = complete_e2b()
    existing.e2b.api_key = "stored-key"
    existing.skill_image = SkillImageConfig(snapshot_id="stored-snapshot", owner_fingerprint="fp")
    incoming = complete_e2b()
    incoming.e2b.api_key = REDACTED_SECRET_PLACEHOLDER
    incoming.e2b.template_id = "new-template"
    incoming.skill_image = SkillImageConfig(snapshot_id="forged-snapshot")

    result = sanitize_sandbox_config(incoming, existing, aes_key_provider=lambda: b"k" * 32)
    assert result.e2b.api_key == "stored-key"
    assert result.e2b.template_id == "new-template"
    assert result.skill_image.snapshot_id == "stored-snapshot"


def test_sanitize_normalizes_cube_dns_and_rejects_invalid_dns():
    incoming = TenantSandboxConfig(
        sandbox_type="cube",
        cube=CubeSandboxConfig(
            api_url="https://203.0.113.1",
            proxy_url="https://203.0.113.2",
            sandbox_domain="cube.example",
            template_id="tpl",
            dns_servers=[" 8.8.8.8 ", "8.8.8.8"],
        ),
    )
    result = sanitize_sandbox_config(incoming, None)
    assert result.cube.dns_servers == ["8.8.8.8"]

    incoming.cube.dns_servers = ["dns.google"]
    with pytest.raises(SandboxConfigBadRequestError, match="dns.google"):
        sanitize_sandbox_config(incoming, None)


def test_network_policy_and_outbound_endpoint_are_validated():
    incoming = TenantSandboxConfig(
        sandbox_type="e2b",
        e2b=E2BSandboxConfig(api_key="key", api_url="http://169.254.169.254", template_id="tpl"),
    )
    with pytest.raises(UnsafeOutboundURLError):
        sanitize_sandbox_config(incoming, None, aes_key_provider=lambda: b"k" * 32)

    incoming.e2b.api_url = "https://203.0.113.10"
    incoming.network = SandboxNetworkPolicy(allow_out=["api.example.com"])
    with pytest.raises(SandboxConfigBadRequestError, match="0.0.0.0/0"):
        sanitize_sandbox_config(incoming, None, aes_key_provider=lambda: b"k" * 32)


def test_secrets_are_refused_when_no_valid_aes_key_is_available():
    incoming = complete_e2b()
    with pytest.raises(SandboxConfigBadRequestError, match="SYSTEM_AES_KEY"):
        sanitize_sandbox_config(incoming, None, aes_key_provider=lambda: None)
    assert sanitize_sandbox_config(TenantSandboxConfig(), None, aes_key_provider=lambda: None)


@pytest.mark.parametrize(
    "incoming",
    [
        TenantSandboxConfig(env_vars={"TOKEN": "secret"}),
        TenantSandboxConfig(
            network=SandboxNetworkPolicy(
                cube_rules=[
                    CubeEgressRule(
                        name="api",
                        host="api.example.com",
                        inject=[CubeHeaderInject(header="X-Key", secret="secret")],
                    )
                ]
            )
        ),
        TenantSandboxConfig(
            network=SandboxNetworkPolicy(
                deny_egress_by_default=True,
                allow_out=["api.example.com"],
                e2b_host_rules=[E2BHostRule("api.example.com", {"X-Key": "secret"})],
            )
        ),
    ],
)
def test_non_provider_secret_carriers_are_included_in_aes_preflight(incoming):
    with pytest.raises(SandboxConfigBadRequestError, match="SYSTEM_AES_KEY"):
        sanitize_sandbox_config(incoming, None, aes_key_provider=lambda: None)


def test_incomplete_and_unknown_backend_configs_are_rejected():
    with pytest.raises(IncompleteSandboxConfigError, match="proxy_url"):
        sanitize_sandbox_config(
            TenantSandboxConfig(sandbox_type="cube", cube=CubeSandboxConfig(api_url="https://203.0.113.1")),
            None,
            aes_key_provider=lambda: b"k" * 32,
        )
    with pytest.raises(SandboxConfigValidationError, match="unsupported sandbox type"):
        sanitize_sandbox_config(TenantSandboxConfig(sandbox_type="quantum"), None)


def test_docker_gate_is_checked_only_for_docker_backend(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/docker.sock")
    docker = TenantSandboxConfig(
        sandbox_type="docker", docker=DockerSandboxConfig(image="runner:1")
    )
    with pytest.raises(DockerSandboxDisabledError, match="WEKNORA_SANDBOX_DOCKER_ENABLED"):
        sanitize_sandbox_config(docker, None, docker_enabled=lambda: False)
    assert sanitize_sandbox_config(docker, None, docker_enabled=lambda: True).docker.image == "runner:1"
    assert (
        sanitize_sandbox_config(
            complete_e2b(),
            None,
            aes_key_provider=lambda: b"x" * 32,
            docker_enabled=lambda: False,
        ).sandbox_type
        == "e2b"
    )


def test_private_endpoint_deployment_gate_runs_before_secret_merge(monkeypatch):
    monkeypatch.delenv("WEKNORA_SANDBOX_ALLOW_PRIVATE_ENDPOINTS", raising=False)
    incoming = TenantSandboxConfig(
        sandbox_type="e2b",
        allow_private_endpoints=True,
        e2b=E2BSandboxConfig(api_key=REDACTED_SECRET_PLACEHOLDER, template_id="tpl"),
    )
    with pytest.raises(UnsafeOutboundURLError, match="deployment opt-in"):
        sanitize_sandbox_config(incoming, complete_e2b(), aes_key_provider=lambda: b"k" * 32)


def test_skill_rollout_and_allocation_modes_are_checked_after_resolving():
    invalid_rollout = complete_e2b(skill_rollout="whenever")
    with pytest.raises(SandboxConfigBadRequestError, match="invalid skill_rollout"):
        sanitize_sandbox_config(invalid_rollout, None, aes_key_provider=lambda: b"k" * 32)

    user_config = complete_e2b(allocation_mode="user")
    with pytest.raises(SandboxConfigBadRequestError, match="allocation_mode=user is not enabled"):
        sanitize_sandbox_config(
            user_config, None, aes_key_provider=lambda: b"k" * 32,
            user_allocation_available=lambda: False,
        )
    saved_user = sanitize_sandbox_config(
        user_config,
        complete_e2b(allocation_mode="user"),
        aes_key_provider=lambda: b"k" * 32,
        user_allocation_available=lambda: False,
    )
    assert saved_user.allocation_mode == "user"

    invalid_mode = complete_e2b(allocation_mode="machine")
    with pytest.raises(SandboxConfigBadRequestError, match="invalid allocation_mode"):
        sanitize_sandbox_config(invalid_mode, None, aes_key_provider=lambda: b"k" * 32)

    invalid_retention = complete_e2b(user_sandbox_empty_retention_days=91)
    with pytest.raises(SandboxConfigBadRequestError, match="between 1 and 90"):
        sanitize_sandbox_config(invalid_retention, None, aes_key_provider=lambda: b"k" * 32)
