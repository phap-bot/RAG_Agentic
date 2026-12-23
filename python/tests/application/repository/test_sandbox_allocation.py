from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.sandbox_allocation import (
    AssignmentIntegrityError,
    PlacementConflictError,
    PersistedAssignment,
    PlacementPin,
    SandboxAllocationRepository,
    SessionRetiredError,
    RetiredSession,
    assignments,
    machines,
    messages,
    metadata as allocation_metadata,
    users,
)
from rag_agentic.application.repository.session_sandbox_pin import (
    metadata as session_metadata,
    sessions,
)
from rag_agentic.sandbox.allocation import UserMachine


@pytest.fixture
def repo():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    session_metadata.create_all(engine)
    allocation_metadata.create_all(engine)
    factory = sessionmaker(engine)
    with factory.begin() as db:
        db.execute(
            insert(sessions).values(
                id="s-1", user_id="", sandbox_config_id=None,
                sandbox_config_tenant_id=0, deleted_at=None,
            )
        )
    try:
        yield SandboxAllocationRepository(factory), factory
    finally:
        engine.dispose()


def test_claim_placement_inserts_assignment_and_projects_pin(repo):
    allocation_repo, factory = repo
    candidate = PersistedAssignment("s-1", 7, "cfg-a")

    claimed = allocation_repo.claim_placement(candidate, None, PlacementPin())

    assert claimed == candidate
    assert allocation_repo.get_assignment("s-1") == candidate
    with factory() as db:
        row = db.execute(
            select(sessions.c.sandbox_config_id, sessions.c.sandbox_config_tenant_id)
            .where(sessions.c.id == "s-1")
        ).one()
    assert row == ("cfg-a", 7)


def test_existing_assignment_is_immutable_and_wins_repeated_claim(repo):
    allocation_repo, factory = repo
    original = PersistedAssignment("s-1", 7, "cfg-a")
    with factory.begin() as db:
        db.execute(insert(assignments).values(
            session_id="s-1", config_tenant_id=7, config_id="cfg-a",
            machine_digest="", released_at=None, cleanup_due_at=None,
        ))
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(sandbox_config_id="cfg-a", sandbox_config_tenant_id=7)
        )

    winner = allocation_repo.claim_placement(
        PersistedAssignment("s-1", 99, "cfg-new"), None, PlacementPin("different", 99)
    )

    assert winner == original


def test_expected_pin_change_returns_conflict_without_inserting(repo):
    allocation_repo, factory = repo
    with factory.begin() as db:
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(sandbox_config_id="cfg-old", sandbox_config_tenant_id=7)
        )

    with pytest.raises(PlacementConflictError):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 7, "cfg-new"), None, PlacementPin("cfg-new", 7)
        )
    assert allocation_repo.get_assignment("s-1") is None


def test_existing_assignment_cannot_overwrite_different_session_pin(repo):
    allocation_repo, factory = repo
    with factory.begin() as db:
        db.execute(insert(assignments).values(
            session_id="s-1", config_tenant_id=7, config_id="cfg-a",
            machine_digest="", released_at=None, cleanup_due_at=None,
        ))
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(sandbox_config_id="cfg-b", sandbox_config_tenant_id=7)
        )

    with pytest.raises(PlacementConflictError):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 7, "cfg-current"), None, PlacementPin()
        )


def test_released_assignment_blocks_reclaim(repo):
    allocation_repo, factory = repo
    released_at = datetime.now(timezone.utc)
    with factory.begin() as db:
        db.execute(insert(assignments).values(
            session_id="s-1", config_tenant_id=7, config_id="cfg-a",
            machine_digest="", released_at=released_at, cleanup_due_at=None,
        ))

    with pytest.raises(SessionRetiredError):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 7, "cfg-b"), None, PlacementPin()
        )


def test_claim_rejects_missing_or_soft_deleted_session(repo):
    allocation_repo, factory = repo
    with pytest.raises(LookupError, match="missing"):
        allocation_repo.claim_placement(
            PersistedAssignment("missing", 7, "cfg-a"), None, PlacementPin()
        )
    with factory.begin() as db:
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(deleted_at=datetime.now(timezone.utc))
        )
    with pytest.raises(LookupError, match="s-1"):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 7, "cfg-a"), None, PlacementPin()
        )


def test_deleted_canonical_web_owner_retires_claim(repo):
    allocation_repo, factory = repo
    owner_id = "0f8fad5b-d9cb-469f-a165-70867728950e"
    with factory.begin() as db:
        db.execute(insert(users).values(id=owner_id, deleted_at=datetime.now(timezone.utc)))
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(user_id=owner_id)
        )

    with pytest.raises(SessionRetiredError, match="owner"):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 7, "cfg-a"), None, PlacementPin()
        )


def test_user_machine_claim_registers_or_reopens_machine(repo):
    allocation_repo, factory = repo
    machine = UserMachine(7, "web-user", 9, "cfg-shared")
    digest = machine.digest("tenant-space")
    candidate = PersistedAssignment("s-1", 9, "cfg-shared", digest)
    with factory.begin() as db:
        db.execute(insert(machines).values(
            machine_digest=digest, owner_tenant_id=7, owner_id="web-user",
            config_tenant_id=9, config_id="cfg-shared",
            empty_since=datetime.now(timezone.utc),
        ))

    claimed = allocation_repo.claim_placement(candidate, machine, PlacementPin())

    assert claimed == candidate
    assert allocation_repo.get_user_machine(digest) == machine
    with factory() as db:
        row = db.execute(
            select(machines.c.empty_since).where(machines.c.machine_digest == digest)
        ).one()
    assert row[0] is None


def test_assignment_and_machine_must_share_the_same_config_address(repo):
    allocation_repo, _ = repo
    machine = UserMachine(7, "web-user", 9, "cfg-shared")
    with pytest.raises(AssignmentIntegrityError):
        allocation_repo.claim_placement(
            PersistedAssignment("s-1", 9, "cfg-other", machine.digest("n")),
            machine,
            PlacementPin(),
        )


def test_checkpoint_presence_is_non_null_not_truthiness(repo):
    allocation_repo, factory = repo
    assert not allocation_repo.has_sandbox_checkpoint("s-1")
    with factory.begin() as db:
        db.execute(insert(messages).values(
            id="m-1", session_id="s-1", sandbox_checkpoint={}
        ))
    assert allocation_repo.has_sandbox_checkpoint("s-1")


def test_retire_sessions_releases_in_input_order_and_marks_machine_empty(repo):
    allocation_repo, factory = repo
    retired_at = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=timezone.utc)
    machine = UserMachine(7, "owner", 9, "cfg-a")
    digest = machine.digest("deployment")
    with factory.begin() as db:
        db.execute(insert(sessions).values(
            id="s-2", user_id="owner", sandbox_config_id=None,
            sandbox_config_tenant_id=0, deleted_at=None,
        ))
        db.execute(insert(sessions).values(
            id="s-3", user_id="owner", sandbox_config_id=None,
            sandbox_config_tenant_id=0, deleted_at=None,
        ))
        db.execute(insert(machines).values(
            machine_digest=digest, owner_tenant_id=7, owner_id="owner",
            config_tenant_id=9, config_id="cfg-a", empty_since=None,
        ))
        db.execute(insert(assignments), [
            {"session_id": "s-1", "config_tenant_id": 9, "config_id": "cfg-a",
             "machine_digest": digest, "released_at": None, "cleanup_due_at": None},
            {"session_id": "s-2", "config_tenant_id": 9, "config_id": "cfg-a",
             "machine_digest": digest, "released_at": None, "cleanup_due_at": None},
        ])

    retired = allocation_repo.retire_sessions(
        ["s-2", "s-1", "s-2", "s-3", "missing"], retired_at
    )

    assert [item.session_id for item in retired] == ["s-2", "s-1", "s-3", "missing"]
    assert all(item.machine_empty for item in retired[:2])
    assert retired[2:] == [RetiredSession("s-3"), RetiredSession("missing")]
    assert retired[0].assignment.released_at == retired_at
    assert retired[0].assignment.cleanup_due_at == retired_at
    assert allocation_repo.get_assignment("s-3").is_tombstone
    assert allocation_repo.get_assignment("missing") is None
    with factory() as db:
        empty_since = db.execute(
            select(machines.c.empty_since).where(machines.c.machine_digest == digest)
        ).scalar_one()
    assert empty_since.replace(tzinfo=timezone.utc) == retired_at


def test_retire_sessions_is_idempotent_for_already_released_assignments(repo):
    allocation_repo, factory = repo
    first = datetime(2026, 1, 2, tzinfo=timezone.utc)
    second = datetime(2026, 1, 3, tzinfo=timezone.utc)
    with factory.begin() as db:
        db.execute(insert(assignments).values(
            session_id="s-1", config_tenant_id=7, config_id="cfg-a",
            machine_digest="", released_at=first, cleanup_due_at=None,
        ))

    retired = allocation_repo.retire_sessions(["s-1", "s-1"], second)

    assert len(retired) == 1
    assert retired[0].assignment.released_at == first
    assert not retired[0].machine_empty


def test_retire_sessions_releases_assignment_for_soft_deleted_session(repo):
    allocation_repo, factory = repo
    retired_at = datetime(2026, 1, 2, tzinfo=timezone.utc)
    with factory.begin() as db:
        db.execute(
            update(sessions)
            .where(sessions.c.id == "s-1")
            .values(deleted_at=retired_at)
        )
        db.execute(insert(assignments).values(
            session_id="s-1", config_tenant_id=7, config_id="cfg-a",
            machine_digest="", released_at=None, cleanup_due_at=None,
        ))

    retired = allocation_repo.retire_sessions(["s-1"], retired_at)

    assert len(retired) == 1
    assert retired[0].assignment.released_at == retired_at
    assert retired[0].assignment.cleanup_due_at is None


def test_delete_sessions_retiring_checks_tenant_and_owner(repo):
    allocation_repo, factory = repo
    with factory.begin() as db:
        db.execute(insert(sessions), [
            {"id": "s-own", "tenant_id": 7, "user_id": "u-1",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-other-owner", "tenant_id": 7, "user_id": "u-2",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-other-tenant", "tenant_id": 8, "user_id": "u-1",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-legacy", "tenant_id": 7, "user_id": "",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
        ])

    retired = allocation_repo.delete_sessions_retiring(
        7,
        {"u-1": ["s-own", "s-own", "s-other-owner", "s-other-tenant", "missing"],
         "": ["s-legacy"]},
        datetime(2026, 1, 2, tzinfo=timezone.utc),
    )

    assert [item.session_id for item in retired] == ["s-legacy", "s-own"]
    assert all(allocation_repo.get_assignment(session_id).is_tombstone
               for session_id in ("s-own", "s-legacy"))
    assert allocation_repo.get_assignment("s-other-owner") is None
    assert allocation_repo.get_assignment("s-other-tenant") is None
    with factory() as db:
        live_ids = db.execute(
            select(sessions.c.id).where(sessions.c.deleted_at.is_(None))
        ).scalars().all()
    assert set(live_ids) == {"s-1", "s-other-owner", "s-other-tenant"}


def test_delete_sessions_retiring_rolls_back_retirement_on_delete_failure(repo):
    allocation_repo, factory = repo
    machine = UserMachine(7, "u-1", 9, "cfg-a")
    digest = machine.digest("deployment")
    with factory.begin() as db:
        db.execute(insert(sessions), [
            {"id": "s-placed", "tenant_id": 7, "user_id": "u-1",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-unplaced", "tenant_id": 7, "user_id": "u-2",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
        ])
        db.execute(insert(machines).values(
            machine_digest=digest, owner_tenant_id=7, owner_id="u-1",
            config_tenant_id=9, config_id="cfg-a", empty_since=None,
        ))
        db.execute(insert(assignments).values(
            session_id="s-placed", config_tenant_id=9, config_id="cfg-a",
            machine_digest=digest, released_at=None, cleanup_due_at=None,
        ))
        db.execute(text(
            "CREATE TRIGGER reject_session_soft_delete BEFORE UPDATE OF deleted_at ON sessions "
            "BEGIN SELECT RAISE(ABORT, 'injected soft-delete failure'); END"
        ))

    with pytest.raises(IntegrityError, match="injected soft-delete failure"):
        allocation_repo.delete_sessions_retiring(
            7,
            {"u-1": ["s-placed"], "u-2": ["s-unplaced"]},
            datetime(2026, 1, 2, tzinfo=timezone.utc),
        )

    assert allocation_repo.get_assignment("s-placed").released_at is None
    assert allocation_repo.get_assignment("s-placed").cleanup_due_at is None
    assert allocation_repo.get_assignment("s-unplaced") is None
    assert allocation_repo.get_user_machine(digest) == machine
    with factory() as db:
        assert db.execute(
            select(sessions.c.deleted_at).where(sessions.c.id == "s-placed")
        ).scalar_one() is None


def test_retire_owner_sessions_includes_stranded_assignments_and_other_tenants(repo):
    allocation_repo, factory = repo
    machine = UserMachine(7, "u-1", 9, "cfg-a")
    digest = machine.digest("deployment")
    with factory.begin() as db:
        db.execute(insert(sessions), [
            {"id": "s-owner", "tenant_id": 7, "user_id": "u-1",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-stranded", "tenant_id": 8, "user_id": "u-2",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
            {"id": "s-other-tenant", "tenant_id": 9, "user_id": "u-1",
             "sandbox_config_id": None, "sandbox_config_tenant_id": 0, "deleted_at": None},
        ])
        db.execute(insert(machines).values(
            machine_digest=digest, owner_tenant_id=7, owner_id="u-1",
            config_tenant_id=9, config_id="cfg-a", empty_since=None,
        ))
        db.execute(insert(assignments).values(
            session_id="s-stranded", config_tenant_id=9, config_id="cfg-a",
            machine_digest=digest, released_at=None, cleanup_due_at=None,
        ))

    retired = allocation_repo.retire_owner_sessions(
        "u-1", datetime(2026, 1, 2, tzinfo=timezone.utc)
    )

    assert {item.session_id for item in retired} == {
        "s-owner", "s-stranded", "s-other-tenant"
    }
    assert all(allocation_repo.get_assignment(session_id).released
               for session_id in ("s-stranded",))
    assert allocation_repo.get_assignment("s-owner").is_tombstone
    assert allocation_repo.get_assignment("s-other-tenant").is_tombstone
    assert allocation_repo.get_user_machine(digest) == machine
    with factory() as db:
        empty_since = db.execute(
            select(machines.c.empty_since).where(machines.c.machine_digest == digest)
        ).scalar_one()
    assert empty_since.replace(tzinfo=timezone.utc) == datetime(
        2026, 1, 2, tzinfo=timezone.utc
    )

