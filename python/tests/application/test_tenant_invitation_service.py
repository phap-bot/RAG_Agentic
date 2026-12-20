from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.application.tenant_invitation import (
    INVITATION_PENDING,
    AlreadyActiveTenantMemberError,
    PendingInvitationExistsError,
)
from rag_agentic.application.tenant_invitation_service import (
    TenantInvitationService,
    invitation_ttl,
)
from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    TenantMembershipActor,
)


class _Repository:
    def __init__(self, *, error=None):
        self.error = error
        self.rows = []

    def create(self, invitation):
        if self.error:
            raise self.error
        invitation.id = len(self.rows) + 1
        invitation.created_at = datetime(2026, 12, 1, tzinfo=timezone.utc)
        invitation.updated_at = invitation.created_at
        self.rows.append(invitation)


class _Members:
    def __init__(self, membership=None, *, error=None):
        self.membership = membership
        self.error = error
        self.calls = []

    def get_membership(self, user_id, tenant_id):
        self.calls.append((user_id, tenant_id))
        if self.error:
            raise self.error
        return self.membership


class _Audit:
    def __init__(self, *, error=None):
        self.error = error
        self.events = []

    def log(self, event):
        self.events.append(event)
        if self.error:
            raise self.error


def _service(*, member=None, repo_error=None, audit=None, now=None, ttl=None):
    repository = _Repository(error=repo_error)
    members = _Members(member)
    service = TenantInvitationService(
        repository,
        members,
        audit,
        now=lambda: now or datetime(2026, 12, 1, tzinfo=timezone.utc),
        ttl_provider=lambda: ttl or timedelta(days=7),
    )
    return service, repository, members


def test_create_persists_pending_invitation_with_expiry_and_audit():
    audit = _Audit()
    service, repository, members = _service(audit=audit)
    actor = TenantMembershipActor(user_id="owner-1", role="owner")

    invitation = service.create(
        9,
        "user-2",
        "contributor",
        "owner-1",
        "Welcome aboard",
        actor=actor,
    )

    assert members.calls == [("user-2", 9)]
    assert repository.rows == [invitation]
    assert invitation.status == INVITATION_PENDING
    assert invitation.expires_at == datetime(2026, 12, 8, tzinfo=timezone.utc)
    assert audit.events[0].action == "rbac.invitation_sent"
    assert audit.events[0].actor_user_id == "owner-1"
    assert audit.events[0].target_user_id == "user-2"
    assert audit.events[0].target_type == "tenant_invitation"
    assert audit.events[0].target_id == "1"
    assert audit.events[0].details == {"invitation_id": 1, "role": "contributor"}


def test_create_rejects_invalid_role_and_api_key_owner_before_lookup():
    service, repository, members = _service()
    with pytest.raises(InvalidTenantRoleError):
        service.create(9, "user-2", "wizard")

    with pytest.raises(APIKeyCannotAssignOwnerError):
        service.create(
            9,
            "user-2",
            "owner",
            actor=TenantMembershipActor(api_key_scoped=True),
        )

    assert members.calls == []
    assert repository.rows == []


def test_create_rejects_existing_active_member_and_duplicate_pending_invitation():
    active = TenantMembership(
        id=1,
        user_id="user-2",
        tenant_id=9,
        role="viewer",
        status="active",
        invited_by=None,
        joined_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    service, repository, _ = _service(member=active)
    with pytest.raises(AlreadyActiveTenantMemberError):
        service.create(9, "user-2", "viewer")
    assert repository.rows == []

    service, repository, _ = _service(
        repo_error=PendingInvitationExistsError("pending invite exists")
    )
    with pytest.raises(PendingInvitationExistsError):
        service.create(9, "user-2", "viewer")
    assert repository.rows == []


def test_create_propagates_member_lookup_failure_and_audit_failure_is_best_effort():
    service, repository, _ = _service(
        audit=_Audit(error=RuntimeError("audit unavailable"))
    )
    invitation = service.create(9, "user-2", "viewer")
    assert invitation.id == 1
    assert len(repository.rows) == 1

    service, repository, _ = _service(
        member=None,
    )
    service._member_lookup = _Members(error=RuntimeError("membership query failed"))
    with pytest.raises(RuntimeError, match="membership query failed"):
        service.create(9, "user-2", "viewer")
    assert repository.rows == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, timedelta(days=7)),
        ("168h", timedelta(days=7)),
        ("2h30m", timedelta(hours=2, minutes=30)),
        ("604800", timedelta(days=7)),
        ("0", timedelta(days=7)),
        ("-2h", timedelta(days=7)),
        ("invalid", timedelta(days=7)),
    ],
)
def test_invitation_ttl_matches_go_duration_and_seconds_fallback(raw, expected):
    assert invitation_ttl(raw) == expected
