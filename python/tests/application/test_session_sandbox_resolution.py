from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.session_sandbox_pin import (
    SandboxPin,
    SessionSandboxPinner,
    sessions,
)
from rag_agentic.application.session_sandbox_resolution import (
    DisabledSandboxManager,
    GLOBAL_DEFAULT_SANDBOX_CONFIG_ID,
    PinnedSessionSandboxResolver,
    SandboxResolveOptions,
    SandboxAssignment,
    SandboxPlacementRequest,
    SandboxSessionDeletedError,
    resolve_sandbox_for_execution,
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


class Placer:
    def __init__(self, assignment=None, winner=None):
        self.assignment = assignment
        self.winner = winner
        self.lookups = []
        self.requests = []

    def lookup(self, context, session_id):
        self.lookups.append((context, session_id))
        return self.assignment

    def place(self, context, request):
        self.requests.append((context, request))
        return self.winner or SandboxAssignment(
            request.session_id, request.config_tenant_id, request.config_id
        )


class Manager:
    def __init__(self, sandbox_type):
        self.sandbox_type = sandbox_type


@pytest.fixture
def session_pinner():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    sessions.create(engine)
    factory = sessionmaker(engine)
    with factory.begin() as db:
        db.execute(insert(sessions).values(
            id="s-1", sandbox_config_id=None, sandbox_config_tenant_id=0, deleted_at=None
        ))
    try:
        yield SessionSandboxPinner(factory)
    finally:
        engine.dispose()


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


def test_execution_pins_only_session_persistent_named_backends(session_pinner):
    resolver = Resolver(Manager("cube"))

    manager, pin = resolve_sandbox_for_execution(
        None, resolver, object(), session_pinner, 7, "s-1", "cfg-cube"
    )

    assert manager.sandbox_type == "cube"
    assert pin == SandboxPin("cfg-cube", 7)
    assert session_pinner.read("s-1") == pin


def test_execution_adopts_existing_pin_and_resolves_its_owner(session_pinner):
    session_pinner.pin("s-1", SandboxPin("cfg-owner", 99))
    expected = Manager("e2b")
    resolver = Resolver(expected)

    manager, pin = resolve_sandbox_for_execution(
        None, resolver, None, session_pinner, 7, "s-1", "new-agent-config"
    )

    assert manager is expected
    assert pin == SandboxPin("cfg-owner", 99)
    assert resolver.calls == [(None, 99, "cfg-owner")]


def test_execution_records_owner_only_after_legacy_pin_resolves(session_pinner):
    session_pinner.pin("s-1", SandboxPin("cfg-legacy"))
    resolver = Resolver(Manager("docker"))

    _, pin = resolve_sandbox_for_execution(
        None, resolver, None, session_pinner, 99, "s-1", ""
    )

    assert pin == SandboxPin("cfg-legacy", 99)
    assert session_pinner.read("s-1") == pin
    assert resolver.calls == [(None, 99, "cfg-legacy")]


def test_execution_does_not_persist_legacy_owner_when_policy_disables(session_pinner):
    session_pinner.pin("s-1", SandboxPin("cfg-legacy"))

    manager, pin = resolve_sandbox_for_execution(
        None, Resolver(error=LookupError("must not resolve")), None,
        session_pinner, 99, "s-1", "", Policy(disabled=True),
    )

    assert isinstance(manager, DisabledSandboxManager)
    assert pin == SandboxPin("cfg-legacy")
    assert session_pinner.read("s-1") == SandboxPin("cfg-legacy")


def test_execution_does_not_pin_stateless_manager(session_pinner):
    resolver = Resolver(Manager("disabled"))

    manager, pin = resolve_sandbox_for_execution(
        None, resolver, None, session_pinner, 7, "s-1", "cfg-local"
    )

    assert manager.sandbox_type == "disabled"
    assert pin == SandboxPin("cfg-local", 7)
    assert session_pinner.read("s-1").is_zero


def test_execution_uses_lite_host_for_unconfigured_agent_without_pinning(session_pinner):
    host = Manager("host")

    manager, pin = resolve_sandbox_for_execution(
        None, None, None, session_pinner, 7, "s-1", "",
        options=SandboxResolveOptions(lite_host_manager=host),
    )

    assert manager is host
    assert pin.is_zero
    assert session_pinner.read("s-1").is_zero


def test_lite_only_ignores_remote_config_and_uses_host_skill_installer():
    host = Manager("host")
    installer = Manager("host")
    options = SandboxResolveOptions(
        lite_host_manager=host, lite_only=True, host_skill_installer=installer
    )

    manager, pin = resolve_sandbox_for_execution(
        None, Resolver(error=LookupError("must not resolve")), None, None,
        7, "s-1", "host", options=options,
    )

    assert manager is installer
    assert pin.is_zero


def test_pinned_resolver_exposes_session_manager_contract(session_pinner):
    expected = Manager("cube")
    config_resolver = Resolver(expected)
    resolved = PinnedSessionSandboxResolver(config_resolver, session_pinner)

    manager = resolved.resolve_for_session(None, 7, "s-1", "cfg-cube")

    assert manager is expected
    assert session_pinner.read("s-1") == SandboxPin("cfg-cube", 7)


def test_placement_lookup_is_authoritative_and_does_not_place(session_pinner):
    expected = Manager("e2b")
    assignment = SandboxAssignment("s-1", 99, "cfg-assigned")
    placer = Placer(assignment=assignment)
    resolver = Resolver(expected)

    manager, pin = resolve_sandbox_for_execution(
        None, resolver, None, session_pinner, 7, "s-1", "cfg-current",
        placer=placer,
    )

    assert manager is expected
    assert pin == SandboxPin("cfg-assigned", 99)
    assert placer.lookups == [(None, "s-1")]
    assert placer.requests == []
    assert resolver.calls == [(None, 99, "cfg-assigned")]


def test_released_placement_blocks_execution(session_pinner):
    placer = Placer(
        assignment=SandboxAssignment(
            "s-1", 7, "cfg-a", datetime.now(timezone.utc)
        )
    )

    with pytest.raises(SandboxSessionDeletedError, match="s-1 is being deleted"):
        resolve_sandbox_for_execution(
            None, Resolver(Manager("cube")), None, session_pinner,
            7, "s-1", "cfg-a", placer=placer,
        )
    assert placer.requests == []


def test_placement_uses_winning_config_after_concurrent_assignment(session_pinner):
    candidate = Manager("cube")
    winner_manager = Manager("e2b")
    resolver = Resolver()
    resolver.resolve = lambda context, tenant_id, config_id: (
        resolver.calls.append((context, tenant_id, config_id))
        or {"cfg-a": candidate, "cfg-b": winner_manager}[config_id]
    )
    placer = Placer(
        winner=SandboxAssignment("s-1", 7, "cfg-b")
    )

    manager, pin = resolve_sandbox_for_execution(
        None, resolver, None, session_pinner, 99, "s-1", "cfg-a",
        placer=placer, session_tenant_id=7,
    )

    assert manager is winner_manager
    assert pin == SandboxPin("cfg-b", 7)
    assert placer.requests == [
        (None, SandboxPlacementRequest(7, "s-1", 99, "cfg-a"))
    ]
    assert resolver.calls == [(None, 99, "cfg-a"), (None, 7, "cfg-b")]


def test_placement_requires_session_tenant_not_config_owner(session_pinner):
    placer = Placer()

    with pytest.raises(ValueError, match="needs its tenant"):
        resolve_sandbox_for_execution(
            None, Resolver(Manager("cube")), None, session_pinner,
            99, "s-1", "cfg-shared", placer=placer,
        )
    assert placer.requests == []

