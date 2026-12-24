from __future__ import annotations

import json

import pytest

from rag_agentic.sandbox.config_validation import SandboxConfigValidationError, SandboxType
from rag_agentic.sandbox.effective_config import (
    DEFAULT_DOCKER_MEMORY_LIMIT_BYTES,
    DEFAULT_E2B_HTTP_TIMEOUT_SECONDS,
    DEFAULT_E2B_SANDBOX_TTL_SECONDS,
    DEFAULT_TERMINAL_IDLE_DISCONNECT_SECONDS,
    EffectiveSandboxConfig,
    default_config,
    detect_local_docker_host,
    docker_backend_enabled,
    effective_template_id,
    clear_docker_backend_enabled_override,
    resolve_effective_config,
    set_docker_backend_enabled,
    skill_image_fingerprint,
)
from rag_agentic.sandbox.outbound_url_policy import UnsafeOutboundURLError
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    DockerSandboxConfig,
    E2BSandboxConfig,
    SkillImageConfig,
    TenantSandboxConfig,
)


def complete_e2b(**kwargs):
    return TenantSandboxConfig(
        sandbox_type="e2b",
        e2b=E2BSandboxConfig(api_key="tenant-key", template_id="tenant-template"),
        **kwargs,
    )


def complete_cube(**kwargs):
    return TenantSandboxConfig(
        sandbox_type="cube",
        cube=CubeSandboxConfig(
            api_url="https://203.0.113.10",
            proxy_url="https://203.0.113.11",
            sandbox_domain="cube.example.com",
            template_id="tpl-base",
        ),
        **kwargs,
    )


def test_none_tenant_keeps_global_values_and_sets_explicit_network_defaults():
    global_config = default_config()
    global_config.sandbox_type = SandboxType.E2B
    global_config.default_timeout_seconds = 120
    global_config.e2b_api_key = "deployment-key"
    resolved = resolve_effective_config(None, global_config)
    assert resolved == global_config
    assert resolved.network.allow_internet_access is True
    assert resolved.network.allow_public_traffic is False


def test_named_config_does_not_inherit_provider_fields_or_mutate_global():
    global_config = EffectiveSandboxConfig(
        sandbox_type=SandboxType.E2B,
        default_timeout_seconds=70,
        e2b_api_key="deployment-key",
        e2b_template="deployment-template",
        e2b_api_url="https://deployment.example",
        e2b_sandbox_domain="deployment.domain",
    )
    resolved = resolve_effective_config(complete_e2b(), global_config)
    assert resolved.default_timeout_seconds == 70
    assert resolved.e2b_api_key == "tenant-key"
    assert resolved.e2b_template == "tenant-template"
    assert resolved.e2b_api_url == ""
    assert resolved.e2b_sandbox_domain == ""
    assert global_config.e2b_api_key == "deployment-key"


def test_nil_environment_map_inherits_but_explicit_empty_map_clears():
    global_config = default_config()
    global_config.env_vars = {"DEPLOYMENT": "value"}
    inherited = resolve_effective_config(complete_e2b(), global_config)
    explicit_empty = resolve_effective_config(complete_e2b(env_vars={}), global_config)
    explicit_values = resolve_effective_config(
        complete_e2b(env_vars={"TENANT": "value"}), global_config
    )
    assert inherited.env_vars == {"DEPLOYMENT": "value"}
    assert explicit_empty.env_vars == {}
    assert explicit_values.env_vars == {"TENANT": "value"}


def test_tenant_timeouts_and_provider_builtins_are_resolved():
    global_config = EffectiveSandboxConfig(
        default_timeout_seconds=70,
        terminal_idle_disconnect_seconds=3 * 60 * 60,
        e2b_sandbox_ttl_seconds=600,
        e2b_http_timeout_seconds=90,
    )
    tenant = complete_e2b(terminal_idle_disconnect_sec=1200, default_timeout_sec=90)
    tenant.e2b.http_timeout_sec = 15
    tenant.e2b.e2b_sandbox_ttl_seconds = 600
    resolved = resolve_effective_config(tenant, global_config)
    assert resolved.default_timeout_seconds == 90
    assert resolved.terminal_idle_disconnect_seconds == 1200
    assert resolved.e2b_http_timeout_seconds == 15
    assert resolved.e2b_sandbox_ttl_seconds == 600

    fallback = resolve_effective_config(complete_e2b(), global_config)
    assert fallback.terminal_idle_disconnect_seconds == DEFAULT_TERMINAL_IDLE_DISCONNECT_SECONDS
    assert fallback.e2b_http_timeout_seconds == DEFAULT_E2B_HTTP_TIMEOUT_SECONDS
    assert fallback.e2b_sandbox_ttl_seconds == DEFAULT_E2B_SANDBOX_TTL_SECONDS
    assert fallback.default_timeout_seconds == 70


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, 900), (-1, 900), (1, 60), (60, 60), (120, 120), (90000, 86400)],
)
def test_terminal_idle_disconnect_clamps_to_supported_range(seconds, expected):
    assert resolve_effective_config(
        complete_e2b(terminal_idle_disconnect_sec=seconds), default_config()
    ).terminal_idle_disconnect_seconds == expected


def test_cube_config_resolves_dns_and_desktop_setting():
    tenant = complete_cube(desktop_enabled=True)
    tenant.cube.dns_servers = [" 8.8.8.8 ", "8.8.8.8"]
    resolved = resolve_effective_config(tenant, default_config())
    assert resolved.cube_dns_servers == ["8.8.8.8"]
    assert resolved.desktop_enabled is True


def test_private_endpoints_require_deployment_opt_in(monkeypatch):
    monkeypatch.delenv("WEKNORA_SANDBOX_ALLOW_PRIVATE_ENDPOINTS", raising=False)
    tenant = TenantSandboxConfig(
        sandbox_type="cube",
        allow_private_endpoints=True,
        cube=CubeSandboxConfig(
            api_url="http://127.0.0.1:33000",
            proxy_url="https://203.0.113.11",
            sandbox_domain="cube.example.com",
            template_id="tpl",
        ),
    )
    with pytest.raises(UnsafeOutboundURLError, match="deployment opt-in"):
        resolve_effective_config(tenant, default_config())

    monkeypatch.setenv("WEKNORA_SANDBOX_ALLOW_PRIVATE_ENDPOINTS", "TrUe")
    assert resolve_effective_config(tenant, default_config()).cube_api_url == "http://127.0.0.1:33000"


def test_unsupported_backend_and_incomplete_backend_are_rejected():
    with pytest.raises(SandboxConfigValidationError, match="unsupported sandbox type"):
        resolve_effective_config(TenantSandboxConfig(sandbox_type="quantum"), default_config())
    with pytest.raises(SandboxConfigValidationError, match="e2b backend requires api_key, template_id"):
        resolve_effective_config(TenantSandboxConfig(sandbox_type="e2b"), default_config())


def test_docker_defaults_validate_host_and_apply_network_policy(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/from-env.sock")
    resolved = resolve_effective_config(
        TenantSandboxConfig(
            sandbox_type="docker",
            docker=DockerSandboxConfig(image="runner:1", network_mode="none"),
        ),
        default_config(),
    )
    assert resolved.docker_host == "unix:///tmp/from-env.sock"
    assert resolved.docker_memory_bytes == DEFAULT_DOCKER_MEMORY_LIMIT_BYTES
    assert resolved.network.allow_internet_access is False


@pytest.mark.parametrize("network_mode", ["host", "container:abc", "named-network"])
def test_docker_rejects_network_namespace_sharing(network_mode):
    with pytest.raises(SandboxConfigValidationError, match="network mode"):
        resolve_effective_config(
            TenantSandboxConfig(
                sandbox_type="docker",
                docker=DockerSandboxConfig(image="runner:1", network_mode=network_mode),
            ),
            default_config(),
        )


def test_docker_requires_image_before_endpoint_errors(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://10.0.0.5:2375")
    with pytest.raises(SandboxConfigValidationError, match="docker backend requires image"):
        resolve_effective_config(TenantSandboxConfig(sandbox_type="docker"), default_config())


def test_docker_remote_tcp_requires_tls_cert_directory(monkeypatch):
    monkeypatch.setenv("WEKNORA_SANDBOX_ALLOW_PRIVATE_ENDPOINTS", "true")
    tenant = TenantSandboxConfig(
        sandbox_type="docker",
        allow_private_endpoints=True,
        docker=DockerSandboxConfig(image="runner:1", host="tcp://10.0.0.5:2376"),
    )
    with pytest.raises(SandboxConfigValidationError, match="requires a TLS certificate directory"):
        resolve_effective_config(tenant, default_config())


def test_skill_snapshot_overrides_only_when_fingerprint_matches():
    tenant = complete_cube()
    tenant.cube.api_key = "api-key"
    tenant.skill_image = SkillImageConfig(
        snapshot_id="snapshot-1",
        owner_fingerprint=skill_image_fingerprint("cube", "api-key", tenant.cube.api_url),
    )
    resolved = resolve_effective_config(tenant, default_config())
    assert resolved.cube_template == "snapshot-1"
    assert resolved.template_from_snapshot is True

    tenant.skill_image.owner_fingerprint = "stale-account"
    fallback = resolve_effective_config(tenant, default_config())
    assert fallback.cube_template == "tpl-base"
    assert fallback.template_from_snapshot is False


def test_cube_snapshot_is_applied_before_completeness_check_even_without_provider_block():
    tenant = TenantSandboxConfig(
        sandbox_type="cube",
        skill_image=SkillImageConfig(
            snapshot_id="snapshot-1",
            owner_fingerprint=skill_image_fingerprint("cube", "", ""),
        ),
    )
    with pytest.raises(SandboxConfigValidationError) as error:
        resolve_effective_config(tenant, default_config())
    assert "api_url, proxy_url, sandbox_domain" in str(error.value)
    assert "template_id" not in str(error.value)


def test_docker_snapshot_identity_uses_stored_host_not_detected_host(monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/desktop.sock")
    tenant = TenantSandboxConfig(
        sandbox_type="docker",
        docker=DockerSandboxConfig(image="base:1"),
    )
    fingerprint = skill_image_fingerprint("docker", "", "local-daemon")
    tenant.skill_image = SkillImageConfig(snapshot_id="skills:2", owner_fingerprint=fingerprint)
    resolved = resolve_effective_config(tenant, default_config())
    assert resolved.docker_host == "unix:///tmp/desktop.sock"
    assert resolved.docker_image == "skills:2"


def test_detect_local_docker_host_reads_docker_context(tmp_path):
    config_dir = tmp_path / "docker"
    meta = config_dir / "contexts" / "meta" / "abcd"
    meta.mkdir(parents=True)
    (config_dir / "config.json").write_text(json.dumps({"currentContext": "colima"}))
    (meta / "meta.json").write_text(
        json.dumps({"Name": "colima", "Endpoints": {"docker": {"Host": "unix:///tmp/colima.sock"}}})
    )
    assert detect_local_docker_host({"DOCKER_CONFIG": str(config_dir)}) == "unix:///tmp/colima.sock"


def test_effective_template_id_selects_provider_field():
    assert effective_template_id(
        EffectiveSandboxConfig(sandbox_type=SandboxType.E2B, e2b_template="e2b-template")
    ) == "e2b-template"
    assert effective_template_id(EffectiveSandboxConfig(sandbox_type=SandboxType.DISABLED)) == ""
    assert effective_template_id(None) == ""


def test_docker_backend_gate_prefers_dynamic_system_setting_over_environment(monkeypatch):
    clear_docker_backend_enabled_override()
    monkeypatch.setenv("WEKNORA_SANDBOX_DOCKER_ENABLED", "true")
    try:
        assert docker_backend_enabled()
        set_docker_backend_enabled(False)
        assert not docker_backend_enabled()
        set_docker_backend_enabled(True)
        monkeypatch.setenv("WEKNORA_SANDBOX_DOCKER_ENABLED", "false")
        assert docker_backend_enabled()
    finally:
        clear_docker_backend_enabled_override()
