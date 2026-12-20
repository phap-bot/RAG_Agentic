from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.tenant_member import (
    SQLTenantMembershipRepository,
    TenantMembershipRepositoryError,
    metadata,
    tenant_members,
)
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    MembershipAlreadyExistsError,
    TenantMembershipActor,
    TenantMembershipAuditEvent,
    TenantMembershipService,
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
