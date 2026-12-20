from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.tenant_invitation import (
    PendingInvitationExistsError,
    TenantInvitation,
    TenantInvitationExpiredError,
    TenantInvitationForbiddenError,
    TenantInvitationNotPendingError,
    TenantInvitationTokenInvalidError,
)
from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.transport.tenant_invitations import (
    TenantInvitationUser,
    TenantInvitationUserNotFoundError,
    create_tenant_invitation_router,
)
from rag_agentic.transport.tenant_members import TenantMemberPrincipal


class _Invitations:
    def __init__(self):
        self.rows = {}
        self.calls = []
        self.create_error = None
        self.revoke_error = None
        self.accept_error = None
        self.decline_error = None
        self.token_error = None
        self.invitation = None
        self.member = _member()

    def list_tenant_invitations_page(
        self, tenant_id, include_terminal, page, page_size
    ):
        self.calls.append(("list_tenant", tenant_id, include_terminal, page, page_size))
        return [self.rows[key] for key in sorted(self.rows, reverse=True)], len(
            self.rows
        )

    def create(self, tenant_id, user_id, role, invited_by, message, *, actor=None):
        self.calls.append(
            ("create", tenant_id, user_id, role, invited_by, message, actor)
        )
        if self.create_error:
            raise self.create_error
        return self.invitation or _invitation(
            tenant_id=tenant_id,
            invitee=user_id,
            role=role,
            invited_by=invited_by,
            message=message,
        )

    def get_by_id(self, invitation_id):
        self.calls.append(("get", invitation_id))
        return self.rows.get(invitation_id)

    def revoke(self, invitation_id, *, actor=None):
        self.calls.append(("revoke", invitation_id, actor))
        if self.revoke_error:
            raise self.revoke_error

    def list_by_invitee(self, user_id, include_terminal):
        self.calls.append(("list_mine", user_id, include_terminal))
        return list(self.rows.values())

    def count_pending_by_invitee(self, user_id):
        self.calls.append(("count", user_id))
        return 3

    def accept(self, invitation_id, caller, *, actor=None):
        self.calls.append(("accept", invitation_id, caller, actor))
        if self.accept_error:
            raise self.accept_error
        return self.member

    def decline(self, invitation_id, caller, *, actor=None):
        self.calls.append(("decline", invitation_id, caller, actor))
        if self.decline_error:
            raise self.decline_error

    def accept_by_token(self, token, caller, *, actor=None):
        self.calls.append(("accept_token", token, caller, actor))
        if self.token_error:
            raise self.token_error
        return self.member

    def mark_pending_accepted_if_exists(self, tenant_id, user_id):
        self.calls.append(("reconcile", tenant_id, user_id))


class _Identity:
    def __init__(self):
        self.users = {
            "invitee": TenantInvitationUser(
                "invitee", "eve@example.com", "Eve", "eve.png", tenant_id=0
            ),
            "owner": TenantInvitationUser(
                "owner", "owner@example.com", "Owner", tenant_id=7
            ),
        }
        self.email_error = None
        self.user_error = None
        self.tenant_error = None
        self.calls = []

    def get_user_by_email(self, email):
        self.calls.append(("email", email))
        if self.email_error:
            raise self.email_error
        return self.users["invitee"]

    def get_user_by_id(self, user_id):
        self.calls.append(("user", user_id))
        if self.user_error:
            raise self.user_error
        return self.users.get(user_id)

    def get_users_by_ids(self, user_ids):
        self.calls.append(("users", user_ids))
        return {user_id: self.users.get(user_id) for user_id in user_ids}

    def update_user_tenant(self, user_id, tenant_id):
        self.calls.append(("update_tenant", user_id, tenant_id))
        current = self.users[user_id]
        self.users[user_id] = TenantInvitationUser(
            current.user_id,
            current.email,
            current.username,
            current.avatar,
            tenant_id,
        )

    def get_tenants_by_ids(self, tenant_ids):
        self.calls.append(("tenants", tenant_ids))
        if self.tenant_error:
            raise self.tenant_error
        return {tenant_id: f"Workspace {tenant_id}" for tenant_id in tenant_ids}

    def get_tenant_name(self, tenant_id):
        self.calls.append(("tenant", tenant_id))
        if self.tenant_error:
            raise self.tenant_error
        return f"Workspace {tenant_id}"


class _Memberships:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def add_member(self, user_id, tenant_id, role, invited_by=None, *, actor=None):
        self.calls.append((user_id, tenant_id, role, invited_by, actor))
        if self.error:
            raise self.error
        return _member(user_id=user_id, tenant_id=tenant_id, role=role)


def _invitation(
    *,
    tenant_id=7,
    invitee="invitee",
    role="viewer",
    invited_by="owner",
    message="hello",
    status="pending",
    token="",
):
    created = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    return TenantInvitation(
        id=12,
        tenant_id=tenant_id,
        invitee_user_id=invitee,
        role=role,
        status=status,
        invited_by=invited_by,
        message=message,
        expires_at=created + timedelta(days=7),
        created_at=created,
        token=token,
    )


def _member(user_id="invitee", tenant_id=7, role="viewer"):
    joined = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    return TenantMembership(
        id=22,
        user_id=user_id,
        tenant_id=tenant_id,
        role=role,
        status="active",
        invited_by="owner",
        joined_at=joined,
        created_at=joined,
        updated_at=joined,
    )


def _client(
    *,
    invitations=None,
    identity=None,
    memberships=None,
    principal=None,
    auto_accept=False,
    frontend_base_url=None,
):
    invitations = invitations or _Invitations()
    identity = identity or _Identity()

    def current_principal():
        return principal or TenantMemberPrincipal(
            tenant_id=7,
            can_view_members=True,
            can_manage_members=True,
            user_id="owner",
            actor_role="owner",
        )

    app = FastAPI()
    app.include_router(
        create_tenant_invitation_router(
            invitations,
            identity,
            principal_dependency=current_principal,
            membership_service=memberships,
            auto_accept_enabled=auto_accept,
            frontend_base_url=frontend_base_url,
        )
    )
    return TestClient(app), invitations, identity


def test_tenant_list_pages_and_only_owner_sees_share_link_url():
    invitations = _Invitations()
    row = _invitation(invitee="", token="share-secret")
    invitations.rows[row.id] = row
    client, service, _ = _client(
        invitations=invitations, frontend_base_url="https://app.example/"
    )
    response = client.get(
        "/tenants/7/invitations",
        params={"include_terminal": "true", "page": "2", "page_size": "10"},
    )
    assert response.status_code == 200
    assert service.calls[0] == ("list_tenant", 7, True, 2, 10)
    assert response.json()["data"]["invitations"][0]["invite_url"] == (
        "https://app.example/register?token=share-secret"
    )

    reader = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, actor_role="viewer"
    )
    client, _, _ = _client(invitations=invitations, principal=reader)
    hidden = client.get("/tenants/7/invitations").json()["data"]["invitations"][0]
    assert "invite_url" not in hidden


def test_create_invitation_projects_user_and_maps_duplicate_and_missing_user():
    invitations = _Invitations()
    client, service, _ = _client(invitations=invitations)
    response = client.post(
        "/tenants/7/invitations",
        json={"email": "  eve@example.com  ", "role": "viewer", "message": "hello"},
    )
    assert response.status_code == 201, response.text
    assert service.calls[0][0:6] == ("create", 7, "invitee", "viewer", "owner", "hello")
    assert response.json()["data"]["invitee_name"] == "Eve"
    assert response.json()["data"]["inviter_name"] == "Owner"

    invitations.create_error = PendingInvitationExistsError("pending invitation exists")
    duplicate = client.post(
        "/tenants/7/invitations", json={"email": "eve@example.com", "role": "viewer"}
    )
    assert duplicate.status_code == 409

    identity = _Identity()
    identity.email_error = TenantInvitationUserNotFoundError()
    client, _, _ = _client(identity=identity)
    missing = client.post(
        "/tenants/7/invitations", json={"email": "eve@example.com", "role": "viewer"}
    )
    assert missing.status_code == 404


def test_auto_accept_creates_member_reconciles_invitation_and_sets_default_tenant():
    invitations = _Invitations()
    memberships = _Memberships()
    client, service, identity = _client(
        invitations=invitations,
        memberships=memberships,
        auto_accept=True,
    )
    response = client.post(
        "/tenants/7/invitations",
        json={"email": "eve@example.com", "role": "viewer"},
    )
    assert response.status_code == 201
    assert response.json()["data"]["user_id"] == "invitee"
    assert memberships.calls[0][0:4] == ("invitee", 7, "viewer", "owner")
    assert ("reconcile", 7, "invitee") in service.calls
    assert ("update_tenant", "invitee", 7) in identity.calls


def test_revoke_hides_other_tenant_rows_and_maps_terminal_state():
    invitations = _Invitations()
    invitations.rows[12] = _invitation(tenant_id=9)
    client, service, _ = _client(invitations=invitations)
    cross_tenant = client.delete("/tenants/7/invitations/12")
    assert cross_tenant.status_code == 404
    assert not any(call[0] == "revoke" for call in service.calls)

    invitations.rows[12] = _invitation()
    invitations.revoke_error = TenantInvitationNotPendingError(
        "invitation is no longer pending"
    )
    terminal = client.delete("/tenants/7/invitations/12")
    assert terminal.status_code == 409


def test_inbox_count_and_tenant_hydration():
    invitations = _Invitations()
    invitations.rows[12] = _invitation()
    client, service, identity = _client(invitations=invitations)
    response = client.get("/me/invitations?include_terminal=true")
    assert response.status_code == 200
    assert response.json()["data"]["invitations"][0]["tenant_name"] == "Workspace 7"
    assert (
        response.json()["data"]["invitations"][0]["invitee_email"] == "eve@example.com"
    )
    assert service.calls[0] == ("list_mine", "owner", True)
    assert ("tenants", [7]) in identity.calls
    count = client.get("/me/invitations/pending-count")
    assert count.json()["data"]["pending_count"] == 3


def test_accept_decline_map_service_errors_and_accept_sets_default_tenant():
    invitations = _Invitations()
    identity = _Identity()
    identity.users["owner"] = TenantInvitationUser(
        "owner", "owner@example.com", "Owner"
    )
    client, service, identity = _client(invitations=invitations, identity=identity)
    accepted = client.post("/me/invitations/12/accept")
    assert accepted.status_code == 200
    assert accepted.json()["data"]["membership"]["tenant_id"] == 7
    assert ("update_tenant", "owner", 7) in identity.calls

    service.accept_error = TenantInvitationForbiddenError("only invitee")
    forbidden = client.post("/me/invitations/12/accept")
    assert forbidden.status_code == 403
    service.decline_error = TenantInvitationExpiredError("invitation has expired")
    expired = client.post("/me/invitations/12/decline")
    assert expired.status_code == 409


def test_accept_by_token_returns_gone_for_invalid_link_and_tenant_name_on_success():
    invitations = _Invitations()
    client, service, _ = _client(invitations=invitations)
    service.token_error = TenantInvitationTokenInvalidError("invalid")
    gone = client.post("/me/invitations/accept-by-token", json={"token": "expired"})
    assert gone.status_code == 410
    service.token_error = None
    accepted = client.post("/me/invitations/accept-by-token", json={"token": " good "})
    assert accepted.status_code == 200
    assert service.calls[-1][0:3] == ("accept_token", "good", "owner")
    assert accepted.json()["data"]["tenant_name"] == "Workspace 7"


def test_self_routes_require_caller_and_input_validation():
    principal = TenantMemberPrincipal(tenant_id=0, can_view_members=False, user_id="")
    client, service, _ = _client(principal=principal)
    assert client.get("/me/invitations").status_code == 401
    assert client.get("/tenants/nope/invitations").status_code == 401
    assert service.calls == []

    authenticated = TenantMemberPrincipal(
        tenant_id=0, can_view_members=False, user_id="user-1"
    )
    client, service, _ = _client(principal=authenticated)
    assert (
        client.post("/me/invitations/accept-by-token", json={"token": " "}).status_code
        == 400
    )
    assert service.calls == []
