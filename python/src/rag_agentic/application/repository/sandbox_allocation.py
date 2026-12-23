"""SQL persistence for session placement claims and shared machine rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    JSON,
    MetaData,
    String,
    Table,
    delete,
    func,
    insert,
    or_,
    select,
    update,
)
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.postgresql import insert as postgres_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.repository.session_sandbox_pin import sessions
from rag_agentic.sandbox.allocation import UserMachine, is_canonical_uuid


metadata = MetaData()
assignments = Table(
    "session_sandbox_assignments",
    metadata,
    Column("session_id", String(36), primary_key=True),
    Column("config_tenant_id", BigInteger, nullable=False, default=0),
    Column("config_id", String(64), nullable=False, default=""),
    Column("machine_digest", String(64), nullable=False, default=""),
    Column("released_at", DateTime(timezone=True)),
    Column("cleanup_due_at", DateTime(timezone=True)),
)
machines = Table(
    "sandbox_user_machines",
    metadata,
    Column("machine_digest", String(64), primary_key=True),
    Column("owner_tenant_id", BigInteger, nullable=False),
    Column("owner_id", String(512), nullable=False),
    Column("config_tenant_id", BigInteger, nullable=False),
    Column("config_id", String(64), nullable=False),
    Column("empty_since", DateTime(timezone=True)),
)
users = Table(
    "users",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("deleted_at", DateTime(timezone=True)),
)
messages = Table(
    "messages",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("session_id", String(36), nullable=False),
    Column("sandbox_checkpoint", JSON),
)


@dataclass(frozen=True, slots=True)
class PlacementPin:
    config_id: str = ""
    tenant_id: int = 0


@dataclass(frozen=True, slots=True)
class PersistedAssignment:
    session_id: str
    config_tenant_id: int
    config_id: str
    machine_digest: str = ""
    released_at: datetime | None = None
    cleanup_due_at: datetime | None = None

    @property
    def released(self) -> bool:
        return self.released_at is not None

    @property
    def is_tombstone(self) -> bool:
        return not self.config_id and self.released


class PlacementConflictError(RuntimeError):
    """The session pin changed while its placement was being decided."""


class SessionRetiredError(RuntimeError):
    """The session or its authenticated web owner is being deleted."""


class AssignmentIntegrityError(RuntimeError):
    """Assignment and shared-machine identities do not agree."""


@dataclass(frozen=True, slots=True)
class RetiredSession:
    session_id: str
    assignment: PersistedAssignment | None = None
    machine_empty: bool = False


@dataclass(frozen=True, slots=True)
class EmptyMachineCursor:
    empty_since: datetime | None = None
    digest: str = ""


@dataclass(frozen=True, slots=True)
class EmptyMachineClaim:
    empty_since: datetime
    config_tenant_id: int
    config_id: str


@dataclass(frozen=True, slots=True)
class PersistedUserMachine:
    machine_digest: str
    owner_tenant_id: int
    owner_id: str
    config_tenant_id: int
    config_id: str
    empty_since: datetime | None = None

    @property
    def machine(self) -> UserMachine:
        return UserMachine(
            owner_tenant_id=self.owner_tenant_id,
            owner_id=self.owner_id,
            config_tenant_id=self.config_tenant_id,
            config_id=self.config_id,
        )


class SandboxAllocationRepository:
    """Persist immutable session assignments using one DB transaction."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def get_assignment(self, session_id: str) -> PersistedAssignment | None:
        with self._session_factory() as db:
            row = db.execute(
                select(assignments).where(assignments.c.session_id == session_id)
            ).mappings().first()
        return _assignment(row)

    def get_user_machine(self, digest: str) -> UserMachine | None:
        with self._session_factory() as db:
            row = db.execute(
                select(machines).where(machines.c.machine_digest == digest)
            ).mappings().first()
        if row is None:
            return None
        return UserMachine(
            owner_tenant_id=int(row["owner_tenant_id"]),
            owner_id=str(row["owner_id"]),
            config_tenant_id=int(row["config_tenant_id"]),
            config_id=str(row["config_id"]),
        )

    def list_user_machines_by_config(
        self, config_tenant_id: int, config_id: str
    ) -> list[PersistedUserMachine]:
        with self._session_factory() as db:
            rows = db.execute(
                select(machines)
                .where(
                    machines.c.config_tenant_id == config_tenant_id,
                    machines.c.config_id == config_id,
                )
                .order_by(machines.c.machine_digest)
            ).mappings()
            return [_persisted_machine(row) for row in rows]

    def list_user_machines_by_owner(
        self, owner_tenant_id: int, owner_id: str
    ) -> list[PersistedUserMachine]:
        query = select(machines).where(machines.c.owner_id == owner_id)
        if owner_tenant_id != 0:
            query = query.where(machines.c.owner_tenant_id == owner_tenant_id)
        with self._session_factory() as db:
            rows = db.execute(query.order_by(machines.c.machine_digest)).mappings()
            return [_persisted_machine(row) for row in rows]

    def list_empty_user_machines(
        self,
        empty_before: datetime,
        after: EmptyMachineCursor,
        limit: int,
    ) -> list[PersistedUserMachine]:
        cutoff = _utc_microsecond(empty_before)
        query = select(machines).where(
            machines.c.empty_since.is_not(None), machines.c.empty_since <= cutoff
        )
        if after.empty_since is not None:
            cursor_time = _utc_microsecond(after.empty_since)
            query = query.where(
                or_(
                    machines.c.empty_since > cursor_time,
                    (machines.c.empty_since == cursor_time)
                    & (machines.c.machine_digest > after.digest),
                )
            )
        with self._session_factory() as db:
            rows = db.execute(
                query.order_by(machines.c.empty_since, machines.c.machine_digest).limit(limit)
            ).mappings()
            return [_persisted_machine(row) for row in rows]

    def count_live_assignments(self, digest: str) -> int:
        with self._session_factory() as db:
            return int(
                db.execute(
                    select(func.count())
                    .select_from(assignments)
                    .where(
                        assignments.c.machine_digest == digest,
                        assignments.c.released_at.is_(None),
                    )
                ).scalar_one()
            )

    def delete_user_machine_if_empty_since(self, digest: str, empty_since: datetime) -> bool:
        expected = _utc_microsecond(empty_since)
        with self._session_factory.begin() as db:
            db.execute(
                select(machines.c.machine_digest)
                .where(machines.c.machine_digest == digest)
                .with_for_update()
            ).first()
            if _count_live_assignments(db, digest) > 0:
                return False
            result = db.execute(
                delete(machines).where(
                    machines.c.machine_digest == digest,
                    machines.c.empty_since == expected,
                )
            )
            return result.rowcount > 0

    def lock_empty_machine(self, digest: str) -> MachineReclaimLock | None:
        db = self._session_factory()
        transaction = db.begin()
        try:
            row = db.execute(
                select(machines)
                .where(machines.c.machine_digest == digest)
                .with_for_update()
            ).mappings().first()
            if row is None or row["empty_since"] is None:
                transaction.rollback()
                db.close()
                return None
            if _count_live_assignments(db, digest) > 0:
                transaction.rollback()
                db.close()
                return None
            machine = _persisted_machine(row)
            return MachineReclaimLock(
                db,
                digest,
                EmptyMachineClaim(
                    empty_since=machine.empty_since,
                    config_tenant_id=machine.config_tenant_id,
                    config_id=machine.config_id,
                ),
            )
        except Exception:
            transaction.rollback()
            db.close()
            raise

    def delete_user_machines_by_config(self, config_tenant_id: int, config_id: str) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                delete(machines).where(
                    machines.c.config_tenant_id == config_tenant_id,
                    machines.c.config_id == config_id,
                )
            )

    def list_due_workspace_cleanups(
        self, now: datetime, limit: int
    ) -> list[PersistedAssignment]:
        with self._session_factory() as db:
            rows = db.execute(
                select(assignments)
                .where(
                    assignments.c.cleanup_due_at.is_not(None),
                    assignments.c.cleanup_due_at <= _utc_microsecond(now),
                )
                .order_by(assignments.c.cleanup_due_at, assignments.c.session_id)
                .limit(limit)
            ).mappings()
            return [assignment for row in rows if (assignment := _assignment(row)) is not None]

    def complete_workspace_cleanup(self, session_id: str) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(assignments)
                .where(assignments.c.session_id == session_id)
                .values(cleanup_due_at=None)
            )

    def retry_workspace_cleanup(self, session_id: str, next_attempt: datetime) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(assignments)
                .where(
                    assignments.c.session_id == session_id,
                    assignments.c.cleanup_due_at.is_not(None),
                )
                .values(cleanup_due_at=_utc_microsecond(next_attempt))
            )


    def has_sandbox_checkpoint(self, session_id: str) -> bool:
        with self._session_factory() as db:
            return bool(
                db.execute(
                    select(messages.c.id)
                    .where(
                        messages.c.session_id == session_id,
                        messages.c.sandbox_checkpoint.is_not(None),
                    )
                    .limit(1)
                ).first()
            )

    def retire_sessions(
        self, session_ids: list[str], at: datetime
    ) -> list[RetiredSession]:
        """Release placements and tombstone unplaced sessions atomically."""
        retired_at = _utc_microsecond(at)
        ordered = list(dict.fromkeys(session_id for session_id in session_ids if session_id))
        if not ordered:
            return []
        with self._session_factory.begin() as db:
            return _retire_sessions_tx(db, ordered, retired_at)

    def delete_sessions_retiring(
        self,
        tenant_id: int,
        ids_by_owner: dict[str, list[str]],
        at: datetime,
    ) -> list[RetiredSession]:
        """Soft-delete tenant sessions with their retirement in one transaction."""
        owners = {
            session_id: owner
            for owner, session_ids in ids_by_owner.items()
            for session_id in session_ids
        }
        ordered_ids = sorted(owners)
        if not ordered_ids:
            return []

        retired_at = _utc_microsecond(at)
        with self._session_factory.begin() as db:
            live_ids: list[str] = []
            for session_id in ordered_ids:
                owner = owners[session_id]
                query = select(sessions.c.id).where(
                    sessions.c.tenant_id == tenant_id,
                    sessions.c.id == session_id,
                    sessions.c.deleted_at.is_(None),
                )
                owner_filter = (
                    sessions.c.user_id == owner
                    if owner
                    else or_(sessions.c.user_id.is_(None), sessions.c.user_id == "")
                )
                found = db.execute(
                    query.where(owner_filter).with_for_update()
                ).first()
                if found is not None:
                    live_ids.append(str(found[0]))
            if not live_ids:
                return []

            retired = _retire_sessions_tx(db, live_ids, retired_at)
            db.execute(
                update(sessions)
                .where(
                    sessions.c.tenant_id == tenant_id,
                    sessions.c.id.in_(live_ids),
                    sessions.c.deleted_at.is_(None),
                )
                .values(deleted_at=_utc_microsecond(datetime.now(timezone.utc)))
            )
            return retired

    def retire_owner_sessions(self, owner_id: str, at: datetime) -> list[RetiredSession]:
        """Retire an account's sessions and any live assignment on its machines."""
        retired_at = _utc_microsecond(at)
        with self._session_factory.begin() as db:
            own_sessions = select(sessions.c.id).where(sessions.c.user_id == owner_id)
            stranded_assignments = (
                select(assignments.c.session_id)
                .select_from(
                    assignments.join(
                        machines,
                        assignments.c.machine_digest == machines.c.machine_digest,
                    )
                )
                .where(
                    machines.c.owner_id == owner_id,
                    assignments.c.released_at.is_(None),
                )
            )
            session_ids = list(db.execute(own_sessions).scalars())
            session_ids.extend(db.execute(stranded_assignments).scalars())
            return _retire_sessions_tx(db, session_ids, retired_at)

    def claim_placement(
        self,
        assignment: PersistedAssignment,
        machine: UserMachine | None,
        expected: PlacementPin,
    ) -> PersistedAssignment:
        output: PersistedAssignment | None = None
        with self._session_factory.begin() as db:
            self._lock_session_owner(db, assignment.session_id)
            current = self._lock_session_pin(db, assignment.session_id)
            existing_row = db.execute(
                select(assignments).where(
                    assignments.c.session_id == assignment.session_id
                )
            ).mappings().first()
            existing = _assignment(existing_row)
            if existing is not None:
                if existing.released:
                    raise SessionRetiredError(
                        f"sandbox: session {assignment.session_id} is retired"
                    )
                self._project_pin(db, existing, current)
                output = existing
            else:
                if current != expected:
                    raise PlacementConflictError("sandbox placement conflict")
                inserted = self._insert_assignment(db, assignment, machine)
                if not inserted:
                    raise PlacementConflictError("sandbox placement conflict")
                self._project_pin(db, assignment, current)
                output = assignment
        assert output is not None
        return output

    @staticmethod
    def _lock_session_owner(db: Session, session_id: str) -> str:
        # Match Go's lock order: read the owner, lock its user row, then lock the session pin.
        row = db.execute(
            select(sessions.c.user_id)
            .where(sessions.c.id == session_id, sessions.c.deleted_at.is_(None))
        ).first()
        if row is None:
            raise LookupError(f"session {session_id!r} not found")
        owner_id = str(row[0] or "")
        if not is_canonical_uuid(owner_id):
            return owner_id
        user = db.execute(
            select(users.c.deleted_at)
            .where(users.c.id == owner_id)
            .with_for_update()
        ).first()
        if user is not None and user[0] is not None:
            raise SessionRetiredError(f"authenticated owner of session {session_id!r} is deleted")
        return owner_id

    @staticmethod
    def _lock_session_pin(db: Session, session_id: str) -> PlacementPin:
        row = db.execute(
            select(sessions.c.sandbox_config_id, sessions.c.sandbox_config_tenant_id)
            .where(sessions.c.id == session_id, sessions.c.deleted_at.is_(None))
            .with_for_update()
        ).first()
        if row is None:
            raise LookupError(f"session {session_id!r} not found")
        return PlacementPin(str(row[0] or ""), int(row[1] or 0))

    @staticmethod
    def _project_pin(
        db: Session, assignment: PersistedAssignment, current: PlacementPin
    ) -> None:
        wanted = PlacementPin(assignment.config_id, assignment.config_tenant_id)
        if current == wanted:
            return
        if current.config_id == "" or (
            current.config_id == wanted.config_id and current.tenant_id == 0
        ):
            db.execute(
                update(sessions)
                .where(sessions.c.id == assignment.session_id)
                .values(
                    sandbox_config_id=wanted.config_id,
                    sandbox_config_tenant_id=wanted.tenant_id,
                )
            )
            return
        raise PlacementConflictError("sandbox placement conflict")

    @staticmethod
    def _insert_assignment(
        db: Session, assignment: PersistedAssignment, machine: UserMachine | None
    ) -> bool:
        if bool(assignment.machine_digest) != (machine is not None):
            raise AssignmentIntegrityError("sandbox assignment and its machine disagree")
        if machine is not None and (
            machine.config_tenant_id != assignment.config_tenant_id
            or machine.config_id != assignment.config_id
        ):
            raise AssignmentIntegrityError("sandbox assignment and its machine disagree")
        machine_digest = assignment.machine_digest

        if machine is not None:
            db.execute(
                select(machines.c.machine_digest)
                .where(machines.c.machine_digest == machine_digest)
                .with_for_update()
            ).first()
        row = {
            "session_id": assignment.session_id,
            "config_tenant_id": assignment.config_tenant_id,
            "config_id": assignment.config_id,
            "machine_digest": machine_digest,
            "released_at": assignment.released_at,
        }
        dialect = db.get_bind().dialect.name
        insert_fn = {
            "postgresql": postgres_insert,
            "sqlite": sqlite_insert,
            "mysql": mysql_insert,
        }.get(dialect)
        if insert_fn is None:
            result = db.execute(insert(assignments).values(**row))
            created = result.rowcount > 0
        else:
            if dialect == "mysql":
                statement = insert_fn(assignments).values(**row).prefix_with("IGNORE")
            else:
                statement = insert_fn(assignments).values(**row).on_conflict_do_nothing(
                    index_elements=[assignments.c.session_id]
                )
            result = db.execute(statement)
            created = result.rowcount > 0
        if not created or machine is None:
            return created

        machine_values = {
            "machine_digest": machine_digest,
            "owner_tenant_id": machine.owner_tenant_id,
            "owner_id": machine.owner_id,
            "config_tenant_id": machine.config_tenant_id,
            "config_id": machine.config_id,
            "empty_since": None,
        }
        machine_insert = insert_fn(machines) if insert_fn else insert(machines)
        statement = machine_insert.values(**machine_values)
        if dialect in {"postgresql", "sqlite"}:
            statement = statement.on_conflict_do_update(
                index_elements=[machines.c.machine_digest],
                set_={"empty_since": None},
            )
        elif dialect == "mysql":
            statement = statement.on_duplicate_key_update(empty_since=None)
        db.execute(statement)
        return True


class MachineReclaimLock:
    """Hold a machine row lock across provider cleanup and registry deletion."""

    def __init__(self, db: Session, digest: str, claim: EmptyMachineClaim) -> None:
        self._db = db
        self._digest = digest
        self._claim = claim
        self._done = False

    def claim(self) -> EmptyMachineClaim:
        return self._claim

    def abort(self) -> None:
        if self._done:
            return
        self._done = True
        try:
            self._db.rollback()
        finally:
            self._db.close()

    def commit_delete(self) -> bool:
        if self._done:
            raise RuntimeError("sandbox allocation: reclaim lock is already closed")
        self._done = True
        try:
            if _count_live_assignments(self._db, self._digest) > 0:
                self._db.rollback()
                return False
            result = self._db.execute(
                delete(machines).where(
                    machines.c.machine_digest == self._digest,
                    machines.c.empty_since == self._claim.empty_since,
                )
            )
            if result.rowcount == 0:
                self._db.rollback()
                return False
            self._db.commit()
            return True
        except Exception:
            self._db.rollback()
            raise
        finally:
            self._db.close()


def _retire_sessions_tx(
    db: Session, session_ids: list[str], retired_at: datetime
) -> list[RetiredSession]:
    ordered = list(dict.fromkeys(session_id for session_id in session_ids if session_id))
    if not ordered:
        return []

    existing_sessions: set[str] = set()
    for session_id in sorted(ordered):
        found = db.execute(
            select(sessions.c.id)
            .where(sessions.c.id == session_id)
            .with_for_update()
        ).first()
        if found is not None:
            existing_sessions.add(session_id)

    by_id: dict[str, PersistedAssignment] = {}
    digests: set[str] = set()
    for session_id in ordered:
        row = db.execute(
            select(assignments)
            .where(assignments.c.session_id == session_id)
            .with_for_update()
        ).mappings().first()
        assignment = _assignment(row)
        if assignment is None:
            if session_id in existing_sessions:
                _insert_tombstone(db, session_id, retired_at)
            continue
        if assignment.is_tombstone:
            continue
        by_id[session_id] = assignment
        if not assignment.released and assignment.machine_digest:
            digests.add(assignment.machine_digest)

    for digest in sorted(digests):
        db.execute(
            select(machines.c.machine_digest)
            .where(machines.c.machine_digest == digest)
            .with_for_update()
        ).first()

    released_ids: set[str] = set()
    output: list[RetiredSession] = []
    for session_id in ordered:
        assignment = by_id.get(session_id)
        if assignment is None or assignment.released:
            output.append(RetiredSession(session_id, assignment))
            continue
        values: dict[str, Any] = {"released_at": retired_at}
        cleanup_due_at = assignment.cleanup_due_at
        if assignment.machine_digest:
            values["cleanup_due_at"] = retired_at
            cleanup_due_at = retired_at
        db.execute(
            update(assignments)
            .where(
                assignments.c.session_id == session_id,
                assignments.c.released_at.is_(None),
            )
            .values(**values)
        )
        released_assignment = PersistedAssignment(
            session_id=assignment.session_id,
            config_tenant_id=assignment.config_tenant_id,
            config_id=assignment.config_id,
            machine_digest=assignment.machine_digest,
            released_at=retired_at,
            cleanup_due_at=cleanup_due_at,
        )
        by_id[session_id] = released_assignment
        released_ids.add(session_id)
        output.append(RetiredSession(session_id, released_assignment))

    machine_empty: set[str] = set()
    for session_id in released_ids:
        assignment = by_id[session_id]
        digest = assignment.machine_digest
        if not digest:
            continue
        live_count = db.execute(
            select(assignments.c.session_id)
            .where(
                assignments.c.machine_digest == digest,
                assignments.c.released_at.is_(None),
            )
            .limit(1)
        ).first()
        if live_count is not None:
            continue
        db.execute(
            update(machines)
            .where(
                machines.c.machine_digest == digest,
                machines.c.empty_since.is_(None),
            )
            .values(empty_since=retired_at)
        )
        machine_empty.add(digest)

    return [
        RetiredSession(
            item.session_id,
            item.assignment,
            bool(
                item.session_id in released_ids
                and item.assignment is not None
                and item.assignment.machine_digest in machine_empty
            ),
        )
        for item in output
    ]


def _assignment(row: Any) -> PersistedAssignment | None:
    if row is None:
        return None
    machine_digest = str(row["machine_digest"] or "")
    return PersistedAssignment(
        session_id=str(row["session_id"]),
        config_tenant_id=int(row["config_tenant_id"] or 0),
        config_id=str(row["config_id"] or ""),
        machine_digest=machine_digest,
        released_at=_as_utc(row["released_at"]),
        cleanup_due_at=_as_utc(row["cleanup_due_at"]),
    )


def _persisted_machine(row: Any) -> PersistedUserMachine:
    return PersistedUserMachine(
        machine_digest=str(row["machine_digest"]),
        owner_tenant_id=int(row["owner_tenant_id"]),
        owner_id=str(row["owner_id"]),
        config_tenant_id=int(row["config_tenant_id"]),
        config_id=str(row["config_id"]),
        empty_since=_as_utc(row["empty_since"]),
    )


def _count_live_assignments(db: Session, digest: str) -> int:
    return int(
        db.execute(
            select(func.count())
            .select_from(assignments)
            .where(
                assignments.c.machine_digest == digest,
                assignments.c.released_at.is_(None),
            )
        ).scalar_one()
    )


def _insert_tombstone(db: Session, session_id: str, retired_at: datetime) -> None:
    dialect = db.get_bind().dialect.name
    insert_fn = {
        "postgresql": postgres_insert,
        "sqlite": sqlite_insert,
        "mysql": mysql_insert,
    }.get(dialect)
    values = {
        "session_id": session_id,
        "config_tenant_id": 0,
        "config_id": "",
        "machine_digest": "",
        "released_at": retired_at,
        "cleanup_due_at": None,
    }
    if insert_fn is None:
        db.execute(insert(assignments).values(**values))
    elif dialect == "mysql":
        db.execute(insert_fn(assignments).values(**values).prefix_with("IGNORE"))
    else:
        db.execute(
            insert_fn(assignments)
            .values(**values)
            .on_conflict_do_nothing(index_elements=[assignments.c.session_id])
        )


def _utc_microsecond(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    return None if value is None else _utc_microsecond(value)


__all__ = [
    "AssignmentIntegrityError",
    "EmptyMachineClaim",
    "EmptyMachineCursor",
    "MachineReclaimLock",
    "PlacementConflictError",
    "PlacementPin",
    "PersistedAssignment",
    "PersistedUserMachine",
    "RetiredSession",
    "SandboxAllocationRepository",
    "SessionRetiredError",
    "messages",
]
