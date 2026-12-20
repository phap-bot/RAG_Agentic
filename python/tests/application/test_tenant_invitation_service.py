import base64
from datetime import datetime, timedelta, timezone

import pytest

from rag_agentic.application.tenant_invitation import (
    INVITATION_ACCEPTED,
    INVITATION_DECLINED,
    INVITATION_EXPIRED,
    INVITATION_PENDING,
    INVITATION_REVOKED,
    AlreadyActiveTenantMemberError,
    PendingInvitationExistsError,
    TenantInvitationForbiddenError,
    TenantInvitationNotFoundError,
    TenantInvitationNotPendingError,
    TenantInvitationTokenInvalidError,
)
from rag_agentic.application.tenant_invitation_service import (
    TenantInvitationService,
    invitation_ttl,
)
from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    MembershipAlreadyExistsError,
    TenantMembershipActor,
)


class _Repository:
    def __init__(
        self, *, error=None, mark_error=None, sweep_error=None, increment_error=None
    ):
        self.error = error
        self.mark_error = mark_error
        self.sweep_error = sweep_error
        self.increment_error = increment_error
        self.rows = []

    def create(self, invitation):
        if self.error:
            raise self.error
        invitation.id = len(self.rows) + 1
        invitation.created_at = datetime(2026, 12, 1, tzinfo=timezone.utc)
        invitation.updated_at = invitation.created_at
        self.rows.append(invitation)

    def get_by_id(self, invitation_id):
        return next((row for row in self.rows if row.id == invitation_id), None)

    def get_pending_by_pair(self, tenant_id, invitee_user_id):
        return next(
            (
                row
                for row in self.rows
                if row.tenant_id == tenant_id
                and row.invitee_user_id == invitee_user_id
                and row.status == INVITATION_PENDING
            ),
            None,
        )

    def get_active_by_token(self, token):
        return next(
            (
                row
                for row in self.rows
                if row.token == token and row.status == INVITATION_PENDING
            ),
            None,
        )

    def increment_accepted_count(self, invitation_id):
        if self.increment_error:
            raise self.increment_error
        self.get_by_id(invitation_id).accepted_count += 1

    def list_by_tenant(self, tenant_id, include_terminal):
        return self._by_tenant(tenant_id, include_terminal)

    def count_by_tenant_list(self, tenant_id, include_terminal):
        return len(self._by_tenant(tenant_id, include_terminal))

    def list_by_tenant_page(self, tenant_id, include_terminal, offset, limit):
        return self._by_tenant(tenant_id, include_terminal)[offset : offset + limit]

    def list_by_invitee(self, invitee_user_id, include_terminal):
        return sorted(
            [
                row
                for row in self.rows
                if row.invitee_user_id == invitee_user_id
                and (include_terminal or row.status == INVITATION_PENDING)
            ],
            key=lambda row: row.id,
            reverse=True,
        )

    def count_pending_by_invitee(self, invitee_user_id):
        return sum(
            row.invitee_user_id == invitee_user_id and row.status == INVITATION_PENDING
            for row in self.rows
        )

    def _by_tenant(self, tenant_id, include_terminal):
        return sorted(
            [
                row
                for row in self.rows
                if row.tenant_id == tenant_id
                and (include_terminal or row.status == INVITATION_PENDING)
            ],
            key=lambda row: row.id,
            reverse=True,
        )

    def mark_status_if_pending(self, invitation_id, status, responded_at):
        if self.mark_error:
            raise self.mark_error
        invitation = self.get_by_id(invitation_id)
        if invitation is None or invitation.status != INVITATION_PENDING:
            raise TenantInvitationNotPendingError("not pending")
        invitation.status = status
        invitation.responded_at = responded_at

    def sweep_expired(self, now):
        if self.sweep_error:
            raise self.sweep_error
        count = 0
        for invitation in self.rows:
            if invitation.status == INVITATION_PENDING and invitation.expires_at < now:
                invitation.status = INVITATION_EXPIRED
                invitation.responded_at = now
                count += 1
        return count


class _Members:
    def __init__(self, membership=None, *, error=None):
        self.membership = membership
        self.error = error
        self.calls = []
        self.add_error = None
        self.add_calls = []

    def get_membership(self, user_id, tenant_id):
        self.calls.append((user_id, tenant_id))
        if self.error:
            raise self.error
        if (
            self.membership is not None
            and self.membership.user_id == user_id
            and self.membership.tenant_id == tenant_id
        ):
            return self.membership
        return None

    def add_member(self, user_id, tenant_id, role, invited_by=None, *, actor=None):
        self.add_calls.append((user_id, tenant_id, role, invited_by, actor))
        if self.add_error:
            raise self.add_error
        joined_at = datetime(2026, 12, 1, tzinfo=timezone.utc)
        self.membership = TenantMembership(
            id=1,
            user_id=user_id,
            tenant_id=tenant_id,
            role=role,
            status="active",
            invited_by=invited_by,
            joined_at=joined_at,
            created_at=joined_at,
            updated_at=joined_at,
        )
        return self.membership


class _Audit:
    def __init__(self, *, error=None):
        self.error = error
        self.events = []

    def log(self, event):
        self.events.append(event)
        if self.error:
            raise self.error


def _service(
    *,
    member=None,
    repo_error=None,
    mark_error=None,
    sweep_error=None,
    increment_error=None,
    audit=None,
    now=None,
    ttl=None,
):
    repository = _Repository(
        error=repo_error,
        mark_error=mark_error,
        sweep_error=sweep_error,
        increment_error=increment_error,
    )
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


def test_accept_only_invitee_and_creates_membership_after_marking_accepted():
    audit = _Audit()
    service, repository, members = _service(audit=audit)
    invitation = service.create(9, "user-2", "admin", "owner-1")

    with pytest.raises(TenantInvitationForbiddenError):
        service.accept(invitation.id, "user-other")
    assert invitation.status == INVITATION_PENDING

    actor = TenantMembershipActor(user_id="user-2", role="viewer")
    membership = service.accept(invitation.id, "user-2", actor=actor)
    stored = repository.get_by_id(invitation.id)
    assert stored.status == INVITATION_ACCEPTED
    assert stored.responded_at is not None
    assert members.add_calls[0][:4] == ("user-2", 9, "admin", "owner-1")
    assert members.add_calls[0][4] == actor
    assert membership.user_id == "user-2"
    assert audit.events[-1].action == "rbac.invitation_accepted"
    with pytest.raises(TenantInvitationNotPendingError):
        service.accept(invitation.id, "user-2")


def test_accept_is_idempotent_if_membership_was_created_before_accept():
    service, repository, members = _service()
    invitation = service.create(9, "user-2", "contributor")
    existing = TenantMembership(
        id=44,
        user_id="user-2",
        tenant_id=9,
        role="viewer",
        status="active",
        invited_by=None,
        joined_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    members.membership = existing
    members.add_error = MembershipAlreadyExistsError("already exists")

    result = service.accept(invitation.id, "user-2")

    assert result == existing
    assert repository.get_by_id(invitation.id).status == INVITATION_ACCEPTED


def test_accept_marks_invitation_before_membership_failure_and_sweep_expires():
    service, repository, members = _service()
    invitation = service.create(9, "user-2", "viewer")
    members.add_error = RuntimeError("membership repository unavailable")

    with pytest.raises(RuntimeError, match="membership repository unavailable"):
        service.accept(invitation.id, "user-2")
    assert repository.get_by_id(invitation.id).status == INVITATION_ACCEPTED

    expired = service.create(10, "user-3", "viewer")
    expired.expires_at = datetime(2026, 11, 30, tzinfo=timezone.utc)
    with pytest.raises(TenantInvitationNotPendingError):
        service.accept(expired.id, "user-3")
    assert repository.get_by_id(expired.id).status == INVITATION_EXPIRED


def test_accept_maps_racing_status_update_and_ignores_lazy_sweep_failure():
    service, repository, _ = _service(
        mark_error=RuntimeError("concurrent transition"),
        sweep_error=RuntimeError("temporary sweep outage"),
    )
    invitation = service.create(9, "user-2", "viewer")

    with pytest.raises(TenantInvitationNotPendingError):
        service.accept(invitation.id, "user-2")
    assert repository.get_by_id(invitation.id).status == INVITATION_PENDING

    service._repository.mark_error = None
    assert service.accept(invitation.id, "user-2").user_id == "user-2"


def test_decline_and_revoke_transition_only_pending_rows():
    audit = _Audit()
    service, repository, _ = _service(audit=audit)
    decline_invitation = service.create(9, "user-2", "viewer")
    with pytest.raises(TenantInvitationForbiddenError):
        service.decline(decline_invitation.id, "user-other")
    service.decline(decline_invitation.id, "user-2")
    declined = repository.get_by_id(decline_invitation.id)
    assert declined.status == INVITATION_DECLINED
    assert declined.responded_at is not None
    assert audit.events[-1].action == "rbac.invitation_declined"
    with pytest.raises(TenantInvitationNotPendingError):
        service.decline(decline_invitation.id, "user-2")

    revoke_invitation = service.create(9, "user-3", "contributor")
    service.revoke(revoke_invitation.id)
    revoked = repository.get_by_id(revoke_invitation.id)
    assert revoked.status == INVITATION_REVOKED
    assert revoked.responded_at is not None
    assert audit.events[-1].action == "rbac.invitation_revoked"


def test_missing_invitation_and_pending_accept_reconciliation():
    service, repository, _ = _service()
    with pytest.raises(TenantInvitationNotFoundError):
        service.accept(999, "user-2")
    with pytest.raises(TenantInvitationNotFoundError):
        service.revoke(999)

    invitation = service.create(9, "user-2", "viewer")
    service.mark_pending_accepted_if_exists(9, "user-2")
    assert repository.get_by_id(invitation.id).status == INVITATION_ACCEPTED
    assert repository.get_pending_by_pair(9, "user-2") is None
    service.mark_pending_accepted_if_exists(9, "user-2")


def test_invitation_reads_filter_order_and_paginate_after_lazy_sweep():
    service, repository, _ = _service()
    first = service.create(9, "user-a", "viewer")
    second = service.create(9, "user-b", "admin")
    third = service.create(9, "user-c", "contributor")
    service.create(10, "user-d", "viewer")
    service.decline(second.id, "user-b")

    pending = service.list_by_tenant(9, include_terminal=False)
    history = service.list_by_tenant(9, include_terminal=True)
    assert [item.id for item in pending] == [third.id, first.id]
    assert [item.id for item in history] == [third.id, second.id, first.id]

    page, total = service.list_tenant_invitations_page(9, True, 2, 2)
    assert total == 3
    assert [item.id for item in page] == [first.id]

    page, total = service.list_tenant_invitations_page(9, True, 0, 1000)
    assert total == 3
    assert [item.id for item in page] == [third.id, second.id, first.id]

    stale = service.create(9, "user-stale", "viewer")
    stale.expires_at = datetime(2026, 11, 30, tzinfo=timezone.utc)
    assert repository.get_by_id(stale.id).status == INVITATION_PENDING
    inbox = service.list_by_invitee("user-stale", True)
    assert inbox[0].status == INVITATION_EXPIRED


def test_pending_count_sweeps_and_excludes_terminal_invitations():
    service, _, _ = _service()
    active = service.create(9, "user-a", "viewer")
    declined = service.create(10, "user-a", "admin")
    expired = service.create(11, "user-a", "contributor")
    service.decline(declined.id, "user-a")
    expired.expires_at = datetime(2026, 11, 30, tzinfo=timezone.utc)

    assert service.count_pending_by_invitee("user-a") == 1
    assert service.list_by_invitee("user-a", False)[0].id == active.id
    assert service.list_by_invitee("user-a", True)[0].id == expired.id


def test_create_share_link_persists_256_bit_base64url_token():
    service, repository, members = _service()
    invitation, plain_token = service.create_share_link(
        9, "contributor", "owner-1", "Join our workspace"
    )
    decoded = base64.urlsafe_b64decode(plain_token + "=" * (-len(plain_token) % 4))

    assert len(decoded) == 32
    assert invitation.token == plain_token
    assert invitation.invitee_user_id == ""
    assert invitation.status == INVITATION_PENDING
    assert repository.get_by_id(invitation.id).token == plain_token
    assert members.calls == []


def test_create_share_link_rejects_invalid_role_and_api_key_owner():
    service, repository, _ = _service()
    with pytest.raises(InvalidTenantRoleError):
        service.create_share_link(9, "wizard")
    with pytest.raises(APIKeyCannotAssignOwnerError):
        service.create_share_link(
            9, "owner", actor=TenantMembershipActor(api_key_scoped=True)
        )
    assert repository.rows == []


def test_lookup_by_token_trims_and_collapses_unknown_expired_or_revoked():
    service, _, _ = _service()
    invitation, token = service.create_share_link(9, "viewer")
    assert service.lookup_by_token(f"  {token}  ").id == invitation.id

    with pytest.raises(TenantInvitationTokenInvalidError):
        service.lookup_by_token("unknown")
    with pytest.raises(TenantInvitationTokenInvalidError):
        service.lookup_by_token("   ")

    invitation.expires_at = datetime(2026, 11, 30, tzinfo=timezone.utc)
    with pytest.raises(TenantInvitationTokenInvalidError):
        service.lookup_by_token(token)


def test_share_link_accept_is_multi_use_increments_count_and_keeps_pending():
    service, repository, members = _service()
    invitation, token = service.create_share_link(9, "admin", "owner-1")

    alice = service.accept_by_token(token, "user-alice")
    bob = service.accept_by_token(token, "user-bob")

    assert alice.user_id == "user-alice"
    assert bob.user_id == "user-bob"
    assert members.add_calls[0][1:4] == (9, "admin", "owner-1")
    stored = repository.get_by_id(invitation.id)
    assert stored.status == INVITATION_PENDING
    assert stored.accepted_count == 2


def test_share_link_accept_reconciles_direct_invitation_and_is_idempotent():
    service, repository, members = _service()
    direct = service.create(9, "user-alice", "viewer")
    share, token = service.create_share_link(9, "viewer")

    member = service.accept_by_token(token, "user-alice")
    assert member.user_id == "user-alice"
    assert repository.get_by_id(direct.id).status == INVITATION_ACCEPTED
    assert repository.get_by_id(share.id).accepted_count == 1

    second_direct = service.create(10, "user-existing", "contributor")
    second_share, second_token = service.create_share_link(10, "viewer")
    existing = TenantMembership(
        id=99,
        user_id="user-existing",
        tenant_id=10,
        role="admin",
        status="active",
        invited_by=None,
        joined_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        created_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
    )
    members.membership = existing
    members.add_error = MembershipAlreadyExistsError("already exists")

    assert service.accept_by_token(second_token, "user-existing") == existing
    assert repository.get_by_id(second_direct.id).status == INVITATION_ACCEPTED
    assert repository.get_by_id(second_share.id).accepted_count == 0


def test_share_link_accept_requires_user_and_accepted_count_is_best_effort():
    service, repository, _ = _service(
        increment_error=RuntimeError("counter unavailable")
    )
    invitation, token = service.create_share_link(9, "viewer")
    with pytest.raises(ValueError, match="newUserID is required"):
        service.accept_by_token(token, "")

    member = service.accept_by_token(token, "user-alice")
    assert member.user_id == "user-alice"
    assert repository.get_by_id(invitation.id).status == INVITATION_PENDING

    service.revoke(invitation.id)
    with pytest.raises(TenantInvitationTokenInvalidError):
        service.accept_by_token(token, "user-bob")
