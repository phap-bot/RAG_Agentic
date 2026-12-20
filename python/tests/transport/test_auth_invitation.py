from datetime import datetime, timedelta, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agentic.application.tenant_invitation import TenantInvitation
from rag_agentic.application.tenant_invitation_service import (
    TenantInvitationTokenInvalidError,
)
from rag_agentic.transport.auth_invitation import (
    AuthRegistrationUser,
    create_auth_invitation_router,
)


class _Invitations:
    def __init__(self):
        self.lookup_error = None
        self.accept_error = None
        self.calls = []

    def lookup_by_token(self, token):
        self.calls.append(("lookup", token))
        if self.lookup_error:
            raise self.lookup_error
        now = datetime(2026, 12, 20, 12, tzinfo=timezone.utc)
        return TenantInvitation(
            id=12,
            tenant_id=42,
            invitee_user_id="",
            role="viewer",
            status="pending",
            invited_by="owner",
            message="welcome",
            expires_at=now + timedelta(days=7),
            created_at=now,
            token=token,
        )

    def accept_by_token(self, token, user_id):
        self.calls.append(("accept", token, user_id))
        if self.accept_error:
            raise self.accept_error
        return None


class _Identity:
    def __init__(self):
        self.existing = None
        self.lookup_error = None
        self.register_error = None
        self.update_errors = []
        self.token_error = None
        self.calls = []
        self.user = None

    def get_user_by_email(self, email):
        self.calls.append(("email", email))
        if self.lookup_error:
            raise self.lookup_error
        return self.existing

    def register_user(self, username, email, password, *, tenant_provisioning):
        self.calls.append(("register", username, email, password, tenant_provisioning))
        if self.register_error:
            raise self.register_error
        self.user = AuthRegistrationUser(
            user_id="new-user",
            username=username,
            email=email,
            avatar="avatar.png",
            created_at=datetime(2026, 12, 20, 12, tzinfo=timezone.utc),
            updated_at=datetime(2026, 12, 20, 12, tzinfo=timezone.utc),
        )
        return self.user

    def update_user_tenant(self, user, tenant_id):
        self.calls.append(("update", tenant_id))
        if self.update_errors:
            error = self.update_errors.pop(0)
            if error:
                raise error
        user.tenant_id = tenant_id

    def delete_user(self, user_id):
        self.calls.append(("delete", user_id))

    def generate_tokens(self, user):
        self.calls.append(("tokens", user.user_id))
        if self.token_error:
            raise self.token_error
        return "access-token", "refresh-token"

    def get_tenant_auth_payload(self, tenant_id, role):
        self.calls.append(("tenant_payload", tenant_id, role))
        return {"id": tenant_id, "name": "Invited Workspace", "role": role}

    def get_tenant_name(self, tenant_id):
        self.calls.append(("tenant_name", tenant_id))
        return "Invited Workspace"


def _client(
    *, invitations=None, identity=None, mode="invite_register", complex_password=False
):
    invitations = invitations or _Invitations()
    identity = identity or _Identity()
    app = FastAPI()
    app.include_router(
        create_auth_invitation_router(
            invitations,
            identity,
            registration_mode=mode,
            complex_password_enabled=complex_password,
        )
    )
    return TestClient(app), invitations, identity


def _request_body(**overrides):
    body = {
        "token": " invite-token ",
        "email": "Alice@Example.com",
        "username": " Alice ",
        "password": "supersecret1",
    }
    body.update(overrides)
    return body


def test_lookup_uses_post_body_and_returns_narrow_invitation_context():
    client, service, _ = _client()
    response = client.post("/auth/invitations/lookup", json={"token": " invite-token "})
    assert response.status_code == 200
    assert service.calls == [("lookup", "invite-token")]
    assert response.json() == {
        "success": True,
        "data": {
            "tenant_id": 42,
            "tenant_name": "Invited Workspace",
            "role": "viewer",
            "expires_at": "2026-12-27T12:00:00Z",
        },
    }


def test_lookup_and_registration_collapse_invalid_tokens_to_gone():
    invitations = _Invitations()
    invitations.lookup_error = TenantInvitationTokenInvalidError("invalid")
    client, _, identity = _client(invitations=invitations)
    assert (
        client.post("/auth/invitations/lookup", json={"token": "bad"}).status_code
        == 410
    )
    assert (
        client.post("/auth/register-by-invite", json=_request_body()).status_code == 410
    )
    assert not any(call[0] == "register" for call in identity.calls)


def test_register_by_invite_normalizes_identity_and_returns_login_response():
    client, invitations, identity = _client()
    response = client.post("/auth/register-by-invite", json=_request_body())
    assert response.status_code == 201
    assert (
        "register",
        "Alice",
        "alice@example.com",
        "supersecret1",
        "tenantless",
    ) in identity.calls
    assert ("update", 42) in identity.calls
    assert ("accept", "invite-token", "new-user") in invitations.calls
    assert response.json() == {
        "success": True,
        "message": "Registration successful",
        "user": {
            "id": "new-user",
            "username": "Alice",
            "email": "alice@example.com",
            "avatar": "avatar.png",
            "tenant_id": 42,
            "is_active": True,
            "can_access_all_tenants": False,
            "is_system_admin": False,
            "preferences": {},
            "created_at": "2026-12-20T12:00:00Z",
            "updated_at": "2026-12-20T12:00:00Z",
        },
        "active_tenant": {"id": 42, "name": "Invited Workspace", "role": "viewer"},
        "memberships": [
            {"tenant_id": 42, "tenant_name": "Invited Workspace", "role": "viewer"}
        ],
        "token": "access-token",
        "refresh_token": "refresh-token",
    }


def test_registration_mode_and_existing_account_are_rejected_before_creation():
    client, _, identity = _client(mode="invite_only")
    disabled = client.post("/auth/register-by-invite", json=_request_body())
    assert disabled.status_code == 403
    assert identity.calls == []

    identity = _Identity()
    identity.existing = AuthRegistrationUser("existing", "Alice", "alice@example.com")
    client, _, identity = _client(identity=identity)
    conflict = client.post("/auth/register-by-invite", json=_request_body())
    assert conflict.status_code == 409
    assert not any(call[0] == "register" for call in identity.calls)


def test_password_policy_and_complex_setting_are_checked_before_user_creation():
    client, _, identity = _client(complex_password=True)
    rejected = client.post("/auth/register-by-invite", json=_request_body())
    assert rejected.status_code == 400
    assert not any(call[0] == "register" for call in identity.calls)


def test_registration_update_failure_deletes_partial_user():
    identity = _Identity()
    identity.update_errors = [RuntimeError("user store unavailable")]
    client, _, identity = _client(identity=identity)
    response = client.post("/auth/register-by-invite", json=_request_body())
    assert response.status_code == 500
    assert ("delete", "new-user") in identity.calls


def test_invite_revoked_during_registration_rolls_back_home_tenant():
    invitations = _Invitations()
    invitations.accept_error = RuntimeError("revoked")
    client, _, identity = _client(invitations=invitations)
    response = client.post("/auth/register-by-invite", json=_request_body())
    assert response.status_code == 410
    assert [call for call in identity.calls if call[0] == "update"] == [
        ("update", 42),
        ("update", 0),
    ]
    assert not any(call[0] == "delete" for call in identity.calls)


def test_failed_invitation_rollback_deletes_half_provisioned_user():
    invitations = _Invitations()
    invitations.accept_error = RuntimeError("revoked")
    identity = _Identity()
    identity.update_errors = [None, RuntimeError("rollback failed")]
    client, _, identity = _client(invitations=invitations, identity=identity)
    response = client.post("/auth/register-by-invite", json=_request_body())
    assert response.status_code == 410
    assert ("delete", "new-user") in identity.calls


def test_registration_validation_and_token_failure_map_errors():
    client, _, identity = _client()
    invalid = client.post(
        "/auth/register-by-invite", json=_request_body(password="short")
    )
    assert invalid.status_code == 400
    assert not any(call[0] == "register" for call in identity.calls)

    identity = _Identity()
    identity.token_error = RuntimeError("token storage unavailable")
    client, _, _ = _client(identity=identity)
    token_failure = client.post("/auth/register-by-invite", json=_request_body())
    assert token_failure.status_code == 500
    assert token_failure.json()["error"]["message"] == "token generation failed"
