from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import sessionmaker
import pytest

from rag_agentic.application.repository.tenant_member import (
    SQLTenantMembershipRepository,
    TenantMembershipLastOwnerError,
    TenantMembershipRowNotFoundError,
    TenantMembershipRepositoryError,
    metadata,
    tenant_members,
)
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    LastActiveOwnerError,
    MembershipAlreadyExistsError,
    TenantMembershipActor,
    TenantMembershipAuditEvent,
    TenantMembershipService,
    TenantMembershipNotFoundError,
)


class _AuditSink:
    def __init__(self, *, fail=False):
        self.events = []
        self.fail = fail

    def log(self, event: TenantMembershipAuditEvent):
        self.events.append(event)
        if self.fail:
            raise RuntimeError("audit unavailable")


class _InsertRace:
    def __init__(self, repository, winning_role):
        self.repository = repository
        self.winning_role = winning_role
        self.raced = False

    def __getattr__(self, name):
        return getattr(self.repository, name)

    def create_membership(
        self, user_id, tenant_id, role, status, invited_by, joined_at
    ):
        if not self.raced:
            self.raced = True
            self.repository.create_membership(
                user_id, tenant_id, self.winning_role, status, invited_by, joined_at
            )
            cause = ValueError("duplicate key value violates unique constraint")
            raise TenantMembershipRepositoryError("create tenant membership") from cause
        return self.repository.create_membership(
            user_id, tenant_id, role, status, invited_by, joined_at
        )


class _RemovalCleanup:
    def __init__(self, *, fail=False):
        self.removed = []
        self.fail = fail

    def cleanup_removed_membership(self, user_id, tenant_id):
        self.removed.append((user_id, tenant_id))
        if self.fail:
            raise RuntimeError("cleanup unavailable")


class _PagingRepository:
    def __init__(self):
        self.count_args = None
        self.page_args = None

    def count_filtered_by_tenant(self, tenant_id, search):
        self.count_args = (tenant_id, search)
        return 247

    def list_paged_by_tenant(self, tenant_id, search, offset, limit):
        self.page_args = (tenant_id, search, offset, limit)
        return []


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, SQLTenantMembershipRepository(sessionmaker(bind=engine))


def test_add_member_persists_active_membership_and_emits_best_effort_audit():
    engine, repository = _repository()
    audit = _AuditSink()
    service = TenantMembershipService(repository, audit)
    try:
        member = service.add_member(
            "new-user",
            7,
            "admin",
            "inviter",
            actor=TenantMembershipActor("actor-user", "owner"),
        )
        assert member.id > 0
        assert (member.role, member.status, member.invited_by) == (
            "admin",
            "active",
            "inviter",
        )
        assert repository.get_membership("new-user", 7) == member
        assert audit.events == [
            TenantMembershipAuditEvent(
                tenant_id=7,
                actor_user_id="actor-user",
                actor_role="owner",
                action="rbac.member_added",
                target_user_id="new-user",
            )
        ]

        failing_audit = TenantMembershipService(repository, _AuditSink(fail=True))
        assert failing_audit.add_member("other-user", 7, "viewer").role == "viewer"
    finally:
        engine.dispose()


def test_add_member_validates_role_api_key_owner_and_duplicate():
    engine, repository = _repository()
    service = TenantMembershipService(repository)
    try:
        try:
            service.add_member("user-1", 7, "unknown")
        except InvalidTenantRoleError:
            pass
        else:
            raise AssertionError("invalid role was accepted")

        api_key = TenantMembershipActor(api_key_scoped=True)
        try:
            service.add_member("user-1", 7, "owner", actor=api_key)
        except APIKeyCannotAssignOwnerError:
            pass
        else:
            raise AssertionError("API key owner assignment was accepted")

        service.add_member("user-1", 7, "contributor")
        try:
            service.add_member("user-1", 7, "contributor")
        except MembershipAlreadyExistsError:
            pass
        else:
            raise AssertionError("duplicate membership was accepted")
    finally:
        engine.dispose()


def test_add_member_maps_partial_unique_index_race_and_allows_readding_deleted_row():
    engine, repository = _repository()
    service = TenantMembershipService(repository)
    try:
        racing_service = TenantMembershipService(_InsertRace(repository, "admin"))
        try:
            racing_service.add_member("raced-user", 7, "contributor")
        except MembershipAlreadyExistsError:
            pass
        else:
            raise AssertionError("duplicate insert race was not mapped")

        with engine.begin() as connection:
            connection.execute(
                tenant_members.update()
                .where(tenant_members.c.user_id == "raced-user")
                .values(deleted_at=datetime.now(timezone.utc))
            )
        readded = service.add_member("raced-user", 7, "viewer")
        assert readded.role == "viewer"
    finally:
        engine.dispose()


def test_ensure_owner_is_idempotent_and_returns_race_winner():
    engine, repository = _repository()
    try:
        service = TenantMembershipService(repository)
        first = service.ensure_owner("owner-user", 7)
        second = service.ensure_owner("owner-user", 7)
        assert first == second
        assert first.role == "owner"

        existing_member = service.add_member("existing-user", 7, "contributor")
        preserved_member = service.ensure_owner("existing-user", 7)
        assert preserved_member == existing_member
        assert preserved_member.role == "contributor"

        race_service = TenantMembershipService(_InsertRace(repository, "admin"))
        winner = race_service.ensure_owner("raced-owner", 7)
        assert winner.role == "admin"
        assert repository.get_membership("raced-owner", 7) == winner
    finally:
        engine.dispose()


def test_update_role_preserves_last_active_owner_and_audits_changes():
    engine, repository = _repository()
    audit = _AuditSink()
    service = TenantMembershipService(repository, audit)
    try:
        service.ensure_owner("owner-1", 7)
        service.add_member("owner-2", 7, "owner")
        actor = TenantMembershipActor("admin-user", "admin")

        service.update_role("owner-1", 7, "admin", actor=actor)
        updated = repository.get_membership("owner-1", 7)
        assert updated is not None and updated.role == "admin"
        assert audit.events[-1] == TenantMembershipAuditEvent(
            tenant_id=7,
            actor_user_id="admin-user",
            actor_role="admin",
            action="rbac.member_role_changed",
            target_user_id="owner-1",
            details={"old_role": "owner", "new_role": "admin"},
        )

        events_before_noop = len(audit.events)
        service.update_role("owner-1", 7, "admin", actor=actor)
        assert len(audit.events) == events_before_noop
        with pytest.raises(LastActiveOwnerError):
            service.update_role("owner-2", 7, "viewer", actor=actor)
        with pytest.raises(InvalidTenantRoleError):
            service.update_role("owner-2", 7, "unknown", actor=actor)
        with pytest.raises(TenantMembershipNotFoundError):
            service.update_role("missing", 7, "admin", actor=actor)
        with pytest.raises(APIKeyCannotAssignOwnerError):
            service.update_role(
                "owner-1", 7, "owner", actor=TenantMembershipActor(api_key_scoped=True)
            )
    finally:
        engine.dispose()


def test_remove_member_blocks_last_owner_and_runs_best_effort_cleanup():
    engine, repository = _repository()
    audit = _AuditSink()
    cleanup = _RemovalCleanup(fail=True)
    service = TenantMembershipService(repository, audit, cleanup)
    try:
        service.ensure_owner("owner-1", 7)
        service.add_member("owner-2", 7, "owner")
        service.add_member("member", 7, "contributor")

        service.remove_member(
            "member", 7, actor=TenantMembershipActor("member", "contributor")
        )
        assert repository.get_membership("member", 7) is None
        assert cleanup.removed == [("member", 7)]
        assert audit.events[-1].action == "rbac.member_left"

        service.remove_member("owner-1", 7)
        assert repository.get_membership("owner-1", 7) is None
        with pytest.raises(LastActiveOwnerError):
            service.remove_member("owner-2", 7)
        with pytest.raises(TenantMembershipNotFoundError):
            service.remove_member("missing", 7)
    finally:
        engine.dispose()


def test_sql_repository_atomic_owner_helpers_and_missing_role_update():
    engine, repository = _repository()
    try:
        lock_sql = str(
            repository._other_active_owners_statement("owner-1", 7).compile(
                dialect=postgresql.dialect()
            )
        )
        assert "FOR UPDATE" in lock_sql
        repository.create_membership(
            "owner-1", 7, "owner", "active", None, datetime.now(timezone.utc)
        )
        with pytest.raises(TenantMembershipLastOwnerError):
            repository.demote_owner_atomically("owner-1", 7, "admin")
        with pytest.raises(TenantMembershipLastOwnerError):
            repository.remove_owner_atomically("owner-1", 7)
        with pytest.raises(TenantMembershipRowNotFoundError):
            repository.update_role("missing", 7, "admin")
    finally:
        engine.dispose()


def test_list_members_page_trims_search_and_clamps_pagination():
    repository = _PagingRepository()
    service = TenantMembershipService(repository)

    members, total = service.list_members_page(7, "  Alice  ", 0, 0)
    assert members == []
    assert total == 247
    assert repository.count_args == (7, "Alice")
    assert repository.page_args == (7, "Alice", 0, 20)

    service.list_members_page(7, "", 3, 500)
    assert repository.page_args == (7, "", 200, 100)
