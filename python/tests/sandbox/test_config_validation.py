from __future__ import annotations

import pytest

from rag_agentic.sandbox.config_validation import (
    IncompleteSandboxConfigError,
    SandboxType,
    SandboxConfigValidationError,
    UnsupportedSandboxTypeError,
    missing_required_fields,
    normalize_cube_dns_servers,
    parse_sandbox_type,
    require_complete_config,
)
from rag_agentic.sandbox.tenant_config import (
    CubeSandboxConfig,
    DockerSandboxConfig,
    E2BSandboxConfig,
    TenantSandboxConfig,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ([], None),
        (["", "  "], None),
        ([" 8.8.8.8 ", "8.8.8.8", "1.1.1.1"], ["8.8.8.8", "1.1.1.1"]),
        (["2001:0db8::1", "2001:db8:0:0::1"], ["2001:db8::1"]),
    ],
)
def test_normalize_cube_dns_servers(raw, expected):
    assert normalize_cube_dns_servers(raw) == expected


def test_normalize_cube_dns_servers_rejects_hostname_with_original_value():
    with pytest.raises(SandboxConfigValidationError, match="dns.google"):
        normalize_cube_dns_servers(["dns.google"])


@pytest.mark.parametrize("backend", list(SandboxType))
def test_parse_sandbox_type_accepts_supported_values(backend):
    assert parse_sandbox_type(backend.value) is backend


def test_parse_sandbox_type_rejects_unknown_value_without_normalizing():
    with pytest.raises(UnsupportedSandboxTypeError, match="' Cube '"):
        parse_sandbox_type(" Cube ")


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (TenantSandboxConfig(sandbox_type="cube"), ["api_url", "proxy_url", "sandbox_domain", "template_id"]),
        (TenantSandboxConfig(sandbox_type="e2b"), ["api_key", "template_id"]),
        (TenantSandboxConfig(sandbox_type="docker"), ["image"]),
        (TenantSandboxConfig(sandbox_type="host"), []),
        (TenantSandboxConfig(sandbox_type="disabled"), []),
    ],
)
def test_missing_required_fields_by_backend(config, expected):
    assert missing_required_fields(config) == expected


def test_complete_config_accepts_optional_cube_key_and_rejects_missing_fields():
    config = TenantSandboxConfig(
        sandbox_type="cube",
        cube=CubeSandboxConfig(
            api_url="https://cube.example",
            proxy_url="https://proxy.example",
            sandbox_domain="sandbox.example",
            template_id="template",
        ),
    )
    require_complete_config(config)
    with pytest.raises(IncompleteSandboxConfigError, match="cube backend requires api_url"):
        require_complete_config(TenantSandboxConfig(sandbox_type="cube"))


def test_complete_config_reads_nested_provider_fields():
    require_complete_config(
        TenantSandboxConfig(sandbox_type="e2b", e2b=E2BSandboxConfig(api_key="key", template_id="tpl"))
    )
    require_complete_config(
        TenantSandboxConfig(sandbox_type="docker", docker=DockerSandboxConfig(image="runner:1"))
    )
