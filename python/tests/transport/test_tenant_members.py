from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    LastActiveOwnerError,
    MembershipAlreadyExistsError,
    TenantMembershipNotFoundError,
)
from rag_agentic.transport.tenant_members import (
    TenantMemberAccount,
    TenantMemberPrincipal,
    TenantMemberUser,
    TenantMemberUserNotFoundError,
    create_tenant_member_router,
)


class _MemberService:
    def __init__(
        self, members=None, total=0, *, fail=False, add_result=None, add_error=None
    ):
        self.members = members or []
        self.total = total
        self.fail = fail
        self.add_result = add_result
        self.add_error = add_error
        self.calls = []
        self.add_calls = []
        self.update_calls = []
        self.update_error = None
        self.remove_calls = []
        self.remove_error = None

    def list_members_page(self, tenant_id, query, page, page_size):
        self.calls.append((tenant_id, query, page, page_size))
        if self.fail:
            raise RuntimeError("database unavailable")
        return self.members, self.total

    def add_member(self, user_id, tenant_id, role, invited_by=None, *, actor=None):
        self.add_calls.append((user_id, tenant_id, role, invited_by, actor))
        if self.add_error:
            raise self.add_error
        return self.add_result

    def update_role(self, user_id, tenant_id, new_role, *, actor=None):
        self.update_calls.append((user_id, tenant_id, new_role, actor))
        if self.update_error:
            raise self.update_error

    def remove_member(self, user_id, tenant_id, *, actor=None):
        self.remove_calls.append((user_id, tenant_id, actor))
        if self.remove_error:
            raise self.remove_error


class _Users:
    def __init__(self, users=None, *, account=None, email_error=None, fail=False):
        self.users = users or {}
        self.account = account or TenantMemberAccount(
            "user-2", "bob@example.com", "Bob", "bob.png"
        )
        self.email_error = email_error
        self.fail = fail
        self.calls = []
        self.email_calls = []

    def get_users_by_ids(self, user_ids):
        self.calls.append(user_ids)
        if self.fail:
            raise RuntimeError("user query unavailable")
        return self.users

    def get_user_by_email(self, email):
        self.email_calls.append(email)
        if self.email_error:
            raise self.email_error
        return self.account


def _membership(user_id="user-1", *, invited_by="admin-1", joined_at=None):
    joined_at = joined_at or datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    return TenantMembership(
        id=1,
        user_id=user_id,
        tenant_id=7,
        role="contributor",
        status="active",
        invited_by=invited_by,
        joined_at=joined_at,
        created_at=joined_at,
        updated_at=joined_at,
    )


def _client(service=None, users=None, principal=None):
    service = service or _MemberService([_membership()], total=1)
    users = users or _Users(
        {"user-1": TenantMemberUser("user@example.com", "User One", "avatar.png")}
    )

    def current_principal():
        return principal or TenantMemberPrincipal(tenant_id=7, can_view_members=True)

    app = FastAPI()
    app.include_router(
        create_tenant_member_router(
            service,
            users,
            principal_dependency=current_principal,
        )
    )
    return TestClient(app), service, users


def test_list_members_validates_and_hydrates_with_one_batch_lookup():
    client, service, users = _client()
    response = client.get(
        "/tenants/7/members",
        params={"q": "  One  ", "page": "2", "page_size": "10"},
    )
    assert response.status_code == 200
    assert service.calls == [(7, "One", 2, 10)]
    assert users.calls == [["user-1"]]
    assert response.json() == {
        "success": True,
        "data": {
            "members": [
                {
                    "user_id": "user-1",
                    "email": "user@example.com",
                    "username": "User One",
                    "avatar": "avatar.png",
                    "role": "contributor",
                    "status": "active",
                    "invited_by": "admin-1",
                    "joined_at": "2026-12-20T12:00:00Z",
                }
            ],
            "total": 1,
            "page": 2,
            "page_size": 10,
        },
    }


def test_list_members_keeps_dangling_members_when_user_batch_lookup_fails():
    member = _membership("ghost-user", invited_by=None)
    users = _Users(fail=True)
    client, _, users = _client(
        _MemberService([member], total=1),
        users,
    )
    response = client.get("/tenants/7/members")
    assert response.status_code == 200
    assert users.calls == [["ghost-user"]]
    assert response.json()["data"]["members"] == [
        {
            "user_id": "ghost-user",
            "email": "",
            "username": "",
            "role": "contributor",
            "status": "active",
            "joined_at": "2026-12-20T12:00:00Z",
        }
    ]


def test_list_members_rejects_invalid_tenant_and_pagination():
    client, service, _ = _client()
    for path, expected in (
        ("/tenants/0/members", 400),
        ("/tenants/not-a-number/members", 400),
        ("/tenants/18446744073709551616/members", 400),
        ("/tenants/7/members?page=0", 400),
        ("/tenants/7/members?page=abc", 400),
        ("/tenants/7/members?page=9223372036854775808", 400),
        ("/tenants/7/members?page_size=101", 400),
        ("/tenants/7/members?page_size=nope", 400),
    ):
        response = client.get(path)
        assert response.status_code == expected
        assert response.json()["success"] is False
    assert service.calls == []


def test_list_members_enforces_viewer_and_path_tenant_rules():
    denied, service, _ = _client(
        principal=TenantMemberPrincipal(tenant_id=7, can_view_members=False)
    )
    assert denied.get("/tenants/7/members").status_code == 403
    mismatch, _, _ = _client(
        principal=TenantMemberPrincipal(tenant_id=8, can_view_members=True)
    )
    assert mismatch.get("/tenants/7/members").status_code == 403
    cross_admin, _, _ = _client(
        principal=TenantMemberPrincipal(
            tenant_id=8,
            can_view_members=True,
            cross_tenant_superuser=True,
        )
    )
    assert cross_admin.get("/tenants/7/members").status_code == 200
    no_workspace, _, _ = _client(
        principal=TenantMemberPrincipal(tenant_id=0, can_view_members=True)
    )
    assert no_workspace.get("/tenants/7/members").status_code == 401
    assert service.calls == []


def test_list_current_members_uses_session_tenant_and_rejects_api_key():
    client, service, _ = _client(
        principal=TenantMemberPrincipal(tenant_id=9, can_view_members=True)
    )
    response = client.get("/tenants/current/members")
    assert response.status_code == 200
    assert service.calls == [(9, "", 1, 20)]

    api_key_client, api_key_service, _ = _client(
        principal=TenantMemberPrincipal(
            tenant_id=9, can_view_members=True, api_key_scoped=True
        )
    )
    denied = api_key_client.get("/tenants/current/members")
    assert denied.status_code == 403
    assert (
        denied.json()["error"]["message"] == "current workspace requires a user session"
    )
    assert api_key_service.calls == []


def test_list_members_maps_service_failure_to_internal_error_envelope():
    client, _, users = _client(_MemberService(fail=True))
    response = client.get("/tenants/7/members")
    assert response.status_code == 500
    assert response.json() == {
        "success": False,
        "error": {
            "code": 1007,
            "message": "failed to list members",
            "details": "database unavailable",
        },
    }
    assert users.calls == []


def test_add_member_resolves_trimmed_email_and_returns_created_member():
    now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
    member = TenantMembership(
        id=2,
        user_id="user-2",
        tenant_id=7,
        role="viewer",
        status="active",
        invited_by="owner-1",
        joined_at=now,
        created_at=now,
        updated_at=now,
    )
    service = _MemberService(add_result=member)
    users = _Users()
    principal = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        user_id="owner-1",
        actor_role="owner",
    )
    client, _, _ = _client(service, users, principal)

    response = client.post(
        "/tenants/7/members",
        json={"email": "bob@example.com", "role": "viewer"},
    )

    assert response.status_code == 201
    assert users.email_calls == ["bob@example.com"]
    assert service.add_calls[0][:4] == ("user-2", 7, "viewer", "owner-1")
    assert service.add_calls[0][4].user_id == "owner-1"
    assert response.json() == {
        "success": True,
        "data": {
            "user_id": "user-2",
            "email": "bob@example.com",
            "username": "Bob",
            "avatar": "bob.png",
            "role": "viewer",
            "status": "active",
            "invited_by": "owner-1",
            "joined_at": "2026-12-20T12:00:00Z",
        },
    }


def test_add_member_rejects_invalid_role_before_user_lookup():
    users = _Users()
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    client, service, _ = _client(users=users, principal=principal)

    response = client.post(
        "/tenants/7/members", json={"email": "bob@example.com", "role": "wizard"}
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == 1010
    assert users.email_calls == []
    assert service.add_calls == []


def test_add_member_rejects_invalid_email_and_requires_owner_context():
    owner = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    client, service, users = _client(principal=owner)
    for email in ("bad", "two@@example.com", " bob@example.com "):
        response = client.post(
            "/tenants/7/members", json={"email": email, "role": "viewer"}
        )
        assert response.status_code == 400
    assert users.email_calls == []
    assert service.add_calls == []

    viewer_client, viewer_service, viewer_users = _client(
        principal=TenantMemberPrincipal(tenant_id=7, can_view_members=True)
    )
    viewer = viewer_client.post(
        "/tenants/7/members",
        json={"email": "bob@example.com", "role": "viewer"},
    )
    assert viewer.status_code == 403
    assert viewer_service.add_calls == []
    assert viewer_users.email_calls == []

    mismatch_client, mismatch_service, mismatch_users = _client(
        principal=TenantMemberPrincipal(
            tenant_id=8, can_view_members=True, can_manage_members=True
        )
    )
    mismatch = mismatch_client.post(
        "/tenants/7/members",
        json={"email": "bob@example.com", "role": "viewer"},
    )
    assert mismatch.status_code == 403
    assert mismatch_service.add_calls == []
    assert mismatch_users.email_calls == []


def test_add_member_maps_unknown_user_duplicate_and_api_key_owner_errors():
    owner = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    request_body = {"email": "bob@example.com", "role": "viewer"}

    missing_client, missing_service, missing_users = _client(
        users=_Users(email_error=TenantMemberUserNotFoundError()), principal=owner
    )
    missing = missing_client.post("/tenants/7/members", json=request_body)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == 1003
    assert missing_service.add_calls == []

    duplicate_client, _, _ = _client(
        _MemberService(add_error=MembershipAlreadyExistsError("already a member")),
        principal=owner,
    )
    duplicate = duplicate_client.post("/tenants/7/members", json=request_body)
    assert duplicate.status_code == 409
    assert duplicate.json()["error"]["message"] == "already a member"

    api_key = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        api_key_scoped=True,
        user_id="system-7",
    )
    api_client, api_service, _ = _client(
        _MemberService(
            add_error=APIKeyCannotAssignOwnerError(
                "API keys cannot assign the owner role"
            )
        ),
        principal=api_key,
    )
    api_response = api_client.post(
        "/tenants/7/members",
        json={"email": "bob@example.com", "role": "owner"},
    )
    assert api_response.status_code == 403
    assert api_service.add_calls[0][3] is None
    assert api_service.add_calls[0][4].api_key_scoped is True


def test_update_member_role_calls_service_and_returns_success():
    principal = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        user_id="owner-1",
        actor_role="owner",
    )
    client, service, _ = _client(principal=principal)

    response = client.put("/tenants/7/members/user-2", json={"role": "admin"})

    assert response.status_code == 200
    assert response.json() == {"success": True}
    assert service.update_calls[0][:3] == ("user-2", 7, "admin")
    assert service.update_calls[0][3].user_id == "owner-1"


def test_update_member_role_validates_before_service_call():
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    client, service, _ = _client(principal=principal)

    invalid_role = client.put("/tenants/7/members/user-2", json={"role": "wizard"})
    blank_user = client.put("/tenants/7/members/%20", json={"role": "viewer"})

    assert invalid_role.status_code == 400
    assert invalid_role.json()["error"]["code"] == 1010
    assert blank_user.status_code == 400
    assert service.update_calls == []


def test_update_member_role_maps_missing_last_owner_and_api_key_errors():
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    client, service, _ = _client(principal=principal)

    service.update_error = TenantMembershipNotFoundError("missing")
    missing = client.put("/tenants/7/members/ghost", json={"role": "viewer"})
    assert missing.status_code == 404
    assert missing.json()["error"]["message"] == "membership not found"

    service.update_error = LastActiveOwnerError("cannot demote the last owner")
    last_owner = client.put("/tenants/7/members/owner-1", json={"role": "viewer"})
    assert last_owner.status_code == 409
    assert last_owner.json()["error"]["message"] == "cannot demote the last owner"

    api_key = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        api_key_scoped=True,
        user_id="system-7",
    )
    api_client, api_service, _ = _client(principal=api_key)
    api_service.update_error = APIKeyCannotAssignOwnerError(
        "API keys cannot assign the owner role"
    )
    denied = api_client.put("/tenants/7/members/user-2", json={"role": "owner"})
    assert denied.status_code == 403
    assert denied.json()["error"]["code"] == 1002
    assert api_service.update_calls[0][3].api_key_scoped is True


def test_remove_member_calls_service_and_returns_success():
    principal = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=True,
        user_id="owner-1",
        actor_role="owner",
    )
    client, service, _ = _client(principal=principal)

    response = client.delete("/tenants/7/members/user-2")

    assert response.status_code == 200
    assert response.json() == {"success": True}
    assert service.remove_calls[0][:2] == ("user-2", 7)
    assert service.remove_calls[0][2].user_id == "owner-1"


def test_remove_member_maps_missing_and_last_owner_errors():
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, can_manage_members=True
    )
    client, service, _ = _client(principal=principal)

    service.remove_error = TenantMembershipNotFoundError("missing")
    missing = client.delete("/tenants/7/members/ghost")
    assert missing.status_code == 404
    assert missing.json()["error"]["message"] == "membership not found"

    service.remove_error = LastActiveOwnerError("cannot remove the last owner")
    last_owner = client.delete("/tenants/7/members/owner-1")
    assert last_owner.status_code == 409
    assert last_owner.json()["error"]["message"] == "cannot remove the last owner"


def test_remove_member_requires_owner_and_matching_tenant():
    for principal in (
        TenantMemberPrincipal(tenant_id=7, can_view_members=True),
        TenantMemberPrincipal(
            tenant_id=8, can_view_members=True, can_manage_members=True
        ),
    ):
        client, service, _ = _client(principal=principal)
        response = client.delete("/tenants/7/members/user-2")
        assert response.status_code == 403
        assert service.remove_calls == []


def test_leave_tenant_removes_the_session_caller_without_owner_role():
    principal = TenantMemberPrincipal(
        tenant_id=7,
        can_view_members=True,
        can_manage_members=False,
        user_id="user-self",
        actor_role="viewer",
    )
    client, service, _ = _client(principal=principal)

    response = client.post("/tenants/7/leave")

    assert response.status_code == 200
    assert response.json() == {"success": True}
    assert service.remove_calls[0][:2] == ("user-self", 7)
    assert service.remove_calls[0][2].user_id == "user-self"


def test_leave_tenant_rejects_missing_caller_or_wrong_tenant():
    no_caller = TenantMemberPrincipal(tenant_id=7, can_view_members=True)
    no_caller_client, no_caller_service, _ = _client(principal=no_caller)
    missing_caller = no_caller_client.post("/tenants/7/leave")
    assert missing_caller.status_code == 401
    assert (
        missing_caller.json()["error"]["message"]
        == "caller user id missing from context"
    )
    assert no_caller_service.remove_calls == []

    mismatch = TenantMemberPrincipal(
        tenant_id=8, can_view_members=True, user_id="user-self"
    )
    mismatch_client, mismatch_service, _ = _client(principal=mismatch)
    denied = mismatch_client.post("/tenants/7/leave")
    assert denied.status_code == 403
    assert mismatch_service.remove_calls == []


def test_leave_tenant_maps_missing_membership_and_last_owner():
    principal = TenantMemberPrincipal(
        tenant_id=7, can_view_members=True, user_id="user-self"
    )
    client, service, _ = _client(principal=principal)

    service.remove_error = TenantMembershipNotFoundError("missing")
    missing = client.post("/tenants/7/leave")
    assert missing.status_code == 404
    assert (
        missing.json()["error"]["message"] == "you are not a member of this workspace"
    )

    service.remove_error = LastActiveOwnerError("cannot leave as last owner")
    last_owner = client.post("/tenants/7/leave")
    assert last_owner.status_code == 409
    assert last_owner.json()["error"]["message"] == "cannot leave as last owner"
