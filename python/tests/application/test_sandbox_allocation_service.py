from __future__ import annotations

import pytest
from sqlalchemy import create_engine, insert, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.sandbox_allocation import (
    PersistedAssignment,
    PlacementConflictError,
    PlacementPin,
    SandboxAllocationRepository,
    SessionRetiredError,
    metadata as allocation_metadata,
)
from rag_agentic.application.repository.session_sandbox_pin import (
    metadata as session_metadata,
    sessions as session_rows,
)
from rag_agentic.application.sandbox_allocation_service import (
    PlaceRequest,
    SandboxAllocationService,
    SandboxSessionDeletedError,
    SharedMachineUnregisteredError,
)
from rag_agentic.sandbox.allocation import (
    Assignment,
    FallbackReason,
    Mode,
    UserMachine,
)


class Repository:
    def __init__(self):
        self.row = None
        self.machine = None
        self.checkpoint = False
        self.checkpoint_calls = []
        self.claims = []
        self.conflicts = 0
        self.claim_error = None

    def get_assignment(self, session_id):
        return self.row

    def get_user_machine(self, digest):
        return self.machine

    def has_sandbox_checkpoint(self, session_id):
        self.checkpoint_calls.append(session_id)
        return self.checkpoint

    def claim_placement(self, row, machine, expected):
        self.claims.append((row, machine, expected))
        if self.claim_error is not None:
            raise self.claim_error
        if self.conflicts:
            self.conflicts -= 1
            raise PlacementConflictError("raced")
        self.row = row
        self.machine = machine
        return row


class Sessions:
    def __init__(self, row):
        self.row = row
        self.calls = []

    def get_by_id(self, tenant_id, session_id):
        self.calls.append((tenant_id, session_id))
        return self.row


class Configs:
    def __init__(self, mode="user", error=None, config=None):
        self.mode = mode
        self.error = error
        self.config = config
        self.calls = []

    def get_by_id(self, tenant_id, config_id):
        self.calls.append((tenant_id, config_id))
        if self.error is not None:
            raise self.error
        if self.config is not None:
            return self.config
        if self.mode is None:
            return None
        return {"config": {"allocation_mode": self.mode}}


def make_session(**overrides):
    row = {
        "id": "0f8fad5b-d9cb-469f-a165-70867728950e",
        "tenant_id": 7,
        "user_id": "u-1",
        "owner_auth_source": "web",
        "sandbox_config_id": "",
        "sandbox_config_tenant_id": 0,
        "description": "",
        "fork_bootstrap": None,
    }
    row.update(overrides)
    return row


def service(session, *, configs=None, checkpoint=False):
    repo = Repository()
    repo.checkpoint = checkpoint
    sessions = Sessions(session)
    configs = configs if configs is not None else Configs()
    allocation_service = SandboxAllocationService(
        repo, configs, sessions, "deployment-a", user_mode_is_available=lambda: True
    )
    session_id = session["id"] if session is not None else "missing-session"
    request = PlaceRequest(7, session_id, 9, "cfg-a")
    return allocation_service, repo, sessions, configs, request


def test_place_creates_user_mode_machine_with_deployment_scoped_digest():
    runner, repo, _, configs, request = service(make_session())

    placed, reason = runner.place_with_reason(request)

    expected_machine = UserMachine(7, "u-1", 9, "cfg-a")
    expected_digest = expected_machine.digest("deployment-a")
    assert placed.mode == Mode.USER
    assert placed.machine == expected_machine
    assert repo.claims[0][0].machine_digest == expected_digest
    assert repo.claims[0][1] == expected_machine
    assert reason == FallbackReason.NONE
    assert configs.calls == [(9, "cfg-a")]


def test_legacy_checkpoint_keeps_session_mode_and_skips_config_mode_read():
    runner, repo, _, configs, request = service(make_session(), checkpoint=True)

    placed, reason = runner.place_with_reason(request)

    assert placed.mode == Mode.SESSION
    assert placed.config_id == "cfg-a"
    assert reason == FallbackReason.LEGACY_SESSION_SANDBOX
    assert repo.checkpoint_calls == [request.session_id]
    assert configs.calls == []


@pytest.mark.parametrize(
    "session",
    [
        make_session(description="skill_maintenance:install"),
        make_session(fork_bootstrap={"snapshot_id": "snap", "consumed_at": None}),
        make_session(sandbox_config_id="cfg-old", sandbox_config_tenant_id=42),
    ],
)
def test_maintenance_fork_bootstrap_and_existing_pin_stay_dedicated(session):
    runner, _, _, configs, request = service(session)

    placed, reason = runner.place_with_reason(request)

    assert placed.mode == Mode.SESSION
    if session["description"].startswith("skill_maintenance:"):
        assert reason == FallbackReason.MAINTENANCE_DEDICATED
    else:
        assert reason == FallbackReason.LEGACY_SESSION_SANDBOX
    if session["sandbox_config_id"]:
        assert placed.config_id == "cfg-old"
        assert placed.config_tenant_id == 42
    if session["description"].startswith("skill_maintenance:"):
        assert configs.calls == [(9, "cfg-a")]
    else:
        assert configs.calls == []


def test_shared_agent_config_uses_pin_owner_then_session_tenant_fallback():
    row = make_session(
        sandbox_config_id="cfg-shared", sandbox_config_tenant_id=99
    )
    runner, repo, _, configs, request = service(row)
    request = PlaceRequest(7, row["id"], 7, "new-config")

    placed, reason = runner.place_with_reason(request)

    assert placed.config_tenant_id == 99
    assert placed.config_id == "cfg-shared"
    assert placed.mode == Mode.SESSION
    assert reason == FallbackReason.LEGACY_SESSION_SANDBOX
    assert configs.calls == []
    assert repo.claims[0][2] == PlacementPin("cfg-shared", 99)


def test_invalid_config_mode_fails_closed_to_session_mode():
    runner, _, _, _, request = service(make_session(), configs=Configs(mode="unknown"))

    placed, reason = runner.place_with_reason(request)

    assert placed.mode == Mode.SESSION
    assert reason == FallbackReason.NONE


def test_config_read_failure_does_not_record_a_placement():
    runner, repo, _, _, request = service(
        make_session(), configs=Configs(error=TimeoutError("config store timeout"))
    )

    with pytest.raises(RuntimeError, match="read config"):
        runner.place(request)
    assert repo.claims == []


def test_placement_conflict_reloads_session_and_retries():
    runner, repo, sessions, _, request = service(make_session())
    repo.conflicts = 1

    placed = runner.place(request)

    assert placed.mode == Mode.USER
    assert len(repo.claims) == 2
    assert sessions.calls == [(7, request.session_id), (7, request.session_id)]


def test_existing_assignment_wins_and_shared_machine_is_hydrated():
    row = make_session()
    runner, repo, sessions, configs, request = service(row)
    machine = UserMachine(7, "u-1", 9, "cfg-existing")
    repo.row = PersistedAssignment(
        request.session_id, 9, "cfg-existing", machine.digest("deployment-a")
    )
    repo.machine = machine

    placed = runner.place(request)

    assert placed.machine == machine
    assert placed.config_id == "cfg-existing"
    assert len(sessions.calls) == 0
    assert configs.calls == []


def test_missing_shared_machine_and_retired_assignment_fail_closed():
    row = make_session()
    runner, repo, _, _, request = service(row)
    repo.row = PersistedAssignment(request.session_id, 9, "cfg-a", "missing-digest")
    with pytest.raises(SharedMachineUnregisteredError):
        runner.place(request)

    repo.row = PersistedAssignment(
        request.session_id, 9, "cfg-a", released_at=object()
    )
    with pytest.raises(SandboxSessionDeletedError):
        runner.place(request)


def test_repository_retirement_error_maps_to_deleted_session():
    runner, repo, _, _, request = service(make_session())
    repo.claim_error = SessionRetiredError("retired")
    with pytest.raises(SandboxSessionDeletedError):
        runner.place(request)


def test_missing_session_is_not_placed():
    runner, repo, _, _, request = service(None)
    with pytest.raises(LookupError, match="not found"):
        runner.place(request)
    assert repo.claims == []


def test_place_service_and_sql_claim_repository_work_together():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    session_metadata.create_all(engine)
    allocation_metadata.create_all(engine)
    factory = sessionmaker(engine)
    session = make_session()
    with factory.begin() as db:
        db.execute(insert(session_rows).values(
            id=session["id"], user_id=session["user_id"],
            sandbox_config_id=None, sandbox_config_tenant_id=0, deleted_at=None,
        ))
    runner = SandboxAllocationService(
        SandboxAllocationRepository(factory), Configs("user"),
        Sessions(session), "deployment-a", user_mode_is_available=lambda: True,
    )
    request = PlaceRequest(7, session["id"], 9, "cfg-a")
    try:
        assignment = runner.place(request)
        assert assignment.mode == Mode.USER
        persisted, found = runner.lookup(session["id"])
        assert found and persisted == assignment
        with factory() as db:
            pin = db.execute(
                select(session_rows.c.sandbox_config_id, session_rows.c.sandbox_config_tenant_id)
                .where(session_rows.c.id == session["id"])
            ).one()
        assert pin == ("cfg-a", 9)
    finally:
        engine.dispose()
