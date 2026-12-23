from __future__ import annotations

import pytest

from rag_agentic.application.session_sandbox_resolution import (
    DisabledSandboxManager,
    GLOBAL_DEFAULT_SANDBOX_CONFIG_ID,
    resolve_tenant_sandbox_for_config,
    workspace_scripts_disabled,
)


class Resolver:
    def __init__(self, manager=None, error=None):
        self.manager = manager if manager is not None else object()
        self.error = error
        self.calls = []

    def resolve(self, context, tenant_id, config_id):
        self.calls.append((context, tenant_id, config_id))
        if self.error is not None:
            raise self.error
        return self.manager


class Policy:
    def __init__(self, disabled=False, error=None):
        self.disabled = disabled
        self.error = error
        self.calls = []

    def workspace_scripts_disabled(self, context, tenant_id):
        self.calls.append((context, tenant_id))
        if self.error is not None:
            raise self.error
        return self.disabled


@pytest.mark.parametrize("config_id", ["", GLOBAL_DEFAULT_SANDBOX_CONFIG_ID])
def test_default_config_resolves_disabled_without_substituting_fallback(config_id):
    fallback = object()
    resolver = Resolver()

    manager = resolve_tenant_sandbox_for_config(None, resolver, fallback, 7, config_id)

    assert isinstance(manager, DisabledSandboxManager)
    assert manager is not fallback
    assert resolver.calls == []


def test_named_config_resolves_for_exact_tenant_and_ignores_fallback():
    context = object()
    fallback = object()
    expected = object()
    resolver = Resolver(expected)

    manager = resolve_tenant_sandbox_for_config(
        context, resolver, fallback, 42, "workspace-config"
    )

    assert manager is expected
    assert manager is not fallback
    assert resolver.calls == [(context, 42, "workspace-config")]


def test_workspace_kill_switch_precedes_named_config_resolution():
    policy = Policy(disabled=True)
    resolver = Resolver()

    manager = resolve_tenant_sandbox_for_config(
        None, resolver, object(), 7, "workspace-config", policy
    )

    assert isinstance(manager, DisabledSandboxManager)
    assert policy.calls == [(None, 7)]
    assert resolver.calls == []


def test_policy_errors_fail_open_and_named_config_still_resolves():
    expected = object()
    resolver = Resolver(expected)
    policy = Policy(error=OSError("policy database unavailable"))

    assert resolve_tenant_sandbox_for_config(
        None, resolver, None, 7, "workspace-config", policy
    ) is expected
    assert resolver.calls == [(None, 7, "workspace-config")]
    assert workspace_scripts_disabled(None, policy, 0) is False


def test_named_config_requires_tenant_and_resolver():
    with pytest.raises(ValueError, match="missing workspace context"):
        resolve_tenant_sandbox_for_config(None, Resolver(), None, 0, "cfg")
    with pytest.raises(RuntimeError, match="per-tenant resolver unavailable"):
        resolve_tenant_sandbox_for_config(None, None, object(), 7, "cfg")


def test_named_config_resolution_error_does_not_fall_back():
    fallback = object()
    resolver = Resolver(error=LookupError("config not found"))

    with pytest.raises(LookupError, match="config not found"):
        resolve_tenant_sandbox_for_config(None, resolver, fallback, 7, "cfg")
    assert resolver.calls == [(None, 7, "cfg")]

