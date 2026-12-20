from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.tenant_invitation import TenantInvitation
from rag_agentic.application.tenant_invitation_service import (
    APIKeyCannotAssignOwnerError,
)
from rag_agentic.transport.tenant_members import TenantMemberPrincipal, TenantMemberUser
from rag_agentic.transport.tenant_invite_links import create_tenant_invite_link_router


class _InvitationService:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def create_share_link(self, tenant_id, role, invited_by, message, *, actor=None):
        self.calls.append((tenant_id, role, invited_by, message, actor))
        if self.error:
            raise self.error
        now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        return (
            TenantInvitation(
                id=12,
                tenant_id=tenant_id,
                invitee_user_id="",
                invited_by=invited_by,
                role=role,
                status="pending",
                message=message,
                expires_at=now + timedelta(days=7),
                created_at=now,
                token="secret-token",
            ),
            "secret-token",
        )


class _Users:
    def __init__(self, users=None, *, fail=False):
        self.users = users or {}
        self.fail = fail
        self.calls = []

    def get_users_by_ids(self, user_ids):
        self.calls.append(user_ids)
        if self.fail:
            raise RuntimeError("user store unavailable")
        return self.users


def _client(service=None, users=None, principal=None, *, base_url=None):
    service = service or _InvitationService()
    users = users or _Users({"owner-7": TenantMemberUser("owner@example.com", "Owner")})

    def current_principal():
        return principal or TenantMemberPrincipal(
            tenant_id=7,
            can_view_members=True,
            can_manage_members=True,
            user_id="owner-7",
            actor_role="owner",
        )

    app = FastAPI()
    app.include_router(
        create_tenant_invite_link_router(
            service,
            users,
            principal_dependency=current_principal,
            frontend_base_url=base_url,
        )
    )
    return TestClient(app), service, users


def test_create_share_link_projects_owner_url_and_inviter():
    client, service, users = _client(base_url="https://app.example.test/")
    response = client.post(
        "/tenants/7/invite-links",
        json={"role": "viewer", "message": "Welcome"},
    )
    assert response.status_code == 201
    assert service.calls[0][0:4] == (7, "viewer", "owner-7", "Welcome")
    assert users.calls == [["owner-7"]]
    assert response.json() == {
        "success": True,
        "data": {
            "id": 12,
            "tenant_id": 7,
            "invitee_user_id": "",
            "invited_by": "owner-7",
            "role": "viewer",
            "status": "pending",
            "message": "Welcome",
            "expires_at": "2026-12-27T12:00:00Z",
            "created_at": "2026-12-20T12:00:00Z",
            "invite_url": "https://app.example.test/register?token=secret-token",
            "is_share_link": True,
            "inviter_email": "owner@example.com",
            "inviter_name": "Owner",
        },
    }


def test_create_share_link_uses_relative_url_without_frontend_origin(monkeypatch):
    monkeypatch.delenv("FRONTEND_BASE_URL", raising=False)
    client, _, _ = _client(base_url="")
    response = client.post("/tenants/7/invite-links", json={"role": "viewer"})
    assert response.status_code == 201
    assert response.json()["data"]["invite_url"] == "/register?token=secret-token"


def test_create_share_link_enforces_tenant_owner_and_role():
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=False
    )
    client, service, _ = _client(principal=principal)
    denied = client.post("/tenants/7/invite-links", json={"role": "viewer"})
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == 1002
    assert service.calls == []

    client, service, _ = _client()
    invalid = client.post("/tenants/7/invite-links", json={"role": "guest"})
    assert invalid.status_code == 400
    assert service.calls == []


def test_create_share_link_maps_api_key_owner_error():
    principal = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        api_key_scoped=True,
        user_id="owner-7",
        actor_role="owner",
    )
    client, _, _ = _client(
        service=_InvitationService(
            APIKeyCannotAssignOwnerError("API keys cannot assign the owner role")
        ),
        principal=principal,
    )
    response = client.post("/tenants/7/invite-links", json={"role": "owner"})
    assert response.status_code == 403
    assert (
        response.json()["error"]["message"] == "API keys cannot assign the owner role"
    )


def test_create_share_link_hides_best_effort_inviter_lookup_failure():
    client, _, users = _client(users=_Users(fail=True))
    response = client.post("/tenants/7/invite-links", json={"role": "viewer"})
    assert response.status_code == 201
    assert "inviter_email" not in response.json()["data"]
    assert users.calls == [["owner-7"]]
