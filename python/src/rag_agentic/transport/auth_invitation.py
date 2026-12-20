"""Public registration and invitation lookup over share-link tokens."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any, Callable, Mapping, Protocol

from fastapi import APIRouter, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.password_policy import (
    ComplexPasswordPolicyError,
    PasswordPolicyError,
    validate_password_policy,
)
from rag_agentic.application.tenant_invitation_service import TenantInvitationService
from rag_agentic.transport.tenant_members import _is_email

logger = logging.getLogger(__name__)
_REGISTRATION_MODES = {"self_serve", "invite_register"}


@dataclass(slots=True)
class AuthRegistrationUser:
    """User fields exposed by the Go-compatible login response."""

    user_id: str
    username: str
    email: str
    avatar: str = ""
    tenant_id: int = 0
    is_active: bool = True
    can_access_all_tenants: bool = False
    is_system_admin: bool = False
    preferences: Mapping[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class AuthInvitationIdentity(Protocol):
    def get_user_by_email(self, email: str) -> AuthRegistrationUser | None: ...

    def register_user(
        self,
        username: str,
        email: str,
        password: str,
        *,
        tenant_provisioning: str,
    ) -> AuthRegistrationUser: ...

    def update_user_tenant(
        self, user: AuthRegistrationUser, tenant_id: int
    ) -> None: ...

    def delete_user(self, user_id: str) -> None: ...

    def generate_tokens(self, user: AuthRegistrationUser) -> tuple[str, str]: ...

    def get_tenant_auth_payload(
        self, tenant_id: int, role: str
    ) -> Mapping[str, Any] | None: ...

    def get_tenant_name(self, tenant_id: int) -> str: ...


class _AuthInvitationFailure(RuntimeError):
    def __init__(
        self,
        status_code: int,
        error_code: int,
        message: str,
        details: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        self.details = details


class _AuthInvitationRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except _AuthInvitationFailure as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={
                        "success": False,
                        "error": {
                            "code": exc.error_code,
                            "message": exc.message,
                            "details": exc.details,
                        },
                    },
                )
            except Exception:
                logger.exception(
                    "public invitation auth request failed path=%s", request.url.path
                )
                return JSONResponse(
                    status_code=500,
                    content={
                        "success": False,
                        "error": {
                            "code": 1007,
                            "message": "authentication request failed",
                            "details": None,
                        },
                    },
                )

        return handle


def _body_error(message: str, details: str | None = None) -> _AuthInvitationFailure:
    return _AuthInvitationFailure(400, 1010, message, details)


def _utc_rfc3339(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    else:
        value = value.astimezone(timezone.utc)
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def _public_user(user: AuthRegistrationUser) -> dict[str, Any]:
    return {
        "id": user.user_id,
        "username": user.username,
        "email": user.email,
        "avatar": user.avatar,
        "tenant_id": user.tenant_id,
        "is_active": user.is_active,
        "can_access_all_tenants": user.can_access_all_tenants,
        "is_system_admin": user.is_system_admin,
        "preferences": dict(user.preferences),
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }


def create_auth_invitation_router(
    invitation_service: TenantInvitationService,
    identity: AuthInvitationIdentity,
    *,
    registration_mode: Callable[[], str] | str = "self_serve",
    complex_password_enabled: Callable[[], bool] | bool = False,
) -> APIRouter:
    """Create unauthenticated lookup and share-link registration routes.

    The host supplies live setting resolvers and its user/token/tenant adapter;
    resolver callables are evaluated on every request to preserve runtime edits.
    """
    router = APIRouter(route_class=_AuthInvitationRoute)

    def mode() -> str:
        return registration_mode() if callable(registration_mode) else registration_mode

    def complex_policy() -> bool:
        return (
            complex_password_enabled()
            if callable(complex_password_enabled)
            else complex_password_enabled
        )

    @router.post("/auth/invitations/lookup")
    async def lookup_invitation(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise _body_error("token is required", str(exc)) from exc
        token = body.get("token", "") if isinstance(body, dict) else ""
        if not isinstance(token, str) or not token.strip():
            raise _body_error("token is required")
        try:
            invitation = invitation_service.lookup_by_token(token.strip())
        except Exception as exc:
            raise _AuthInvitationFailure(
                410,
                1003,
                "invitation link is invalid or has been revoked",
            ) from exc
        try:
            tenant_name = identity.get_tenant_name(invitation.tenant_id)
        except Exception:
            tenant_name = ""
        data: dict[str, Any] = {
            "tenant_id": invitation.tenant_id,
            "role": invitation.role,
            "expires_at": _utc_rfc3339(invitation.expires_at),
        }
        if tenant_name:
            data["tenant_name"] = tenant_name
        return {"success": True, "data": data}

    @router.post("/auth/register-by-invite", status_code=201)
    async def register_by_invite(request: Request) -> dict[str, Any]:
        if mode() not in _REGISTRATION_MODES:
            raise _AuthInvitationFailure(403, 1002, "Registration is disabled")
        try:
            body = await request.json()
        except Exception as exc:
            raise _body_error("Invalid registration parameters", str(exc)) from exc
        if not isinstance(body, dict):
            raise _body_error(
                "Invalid registration parameters", "request body must be an object"
            )

        token = body.get("token")
        email = body.get("email")
        username = body.get("username")
        password = body.get("password")
        if not isinstance(token, str) or not isinstance(email, str):
            raise _body_error("Invalid registration parameters")
        if not isinstance(username, str) or not isinstance(password, str):
            raise _body_error("Invalid registration parameters")
        if not _is_email(email):
            raise _body_error("Invalid registration parameters", "email must be valid")
        if not 2 <= len(username) <= 50:
            raise _body_error(
                "Invalid registration parameters", "username must be 2-50 characters"
            )
        token = token.strip()
        email = email.strip().lower()
        username = username.strip()
        if not token or not email or not username or not password:
            raise _body_error("token, email, username and password are required")
        if len(password) < 6:
            raise _body_error(
                "Invalid registration parameters",
                "password must be at least 6 characters",
            )

        try:
            invitation = invitation_service.lookup_by_token(token)
        except Exception as exc:
            raise _AuthInvitationFailure(
                410,
                1003,
                "invitation link is invalid or has been revoked",
            ) from exc

        # The Go handler intentionally ignores lookup errors here; only a
        # successfully resolved account blocks this new-account flow.
        try:
            existing = identity.get_user_by_email(email)
        except Exception:
            existing = None
        if existing is not None:
            raise _AuthInvitationFailure(
                409,
                1005,
                "this email already has an account; please log in to join the workspace",
            )

        try:
            validate_password_policy(password, complex_policy())
        except (PasswordPolicyError, ComplexPasswordPolicyError) as exc:
            raise _body_error(str(exc)) from exc

        try:
            user = identity.register_user(
                username,
                email,
                password,
                tenant_provisioning="tenantless",
            )
        except Exception as exc:
            # Match Go RegisterByInvite: registration service errors are
            # returned as a bad-request response and passwords are not logged.
            raise _AuthInvitationFailure(400, 1010, str(exc)) from exc

        try:
            identity.update_user_tenant(user, invitation.tenant_id)
        except Exception as exc:
            try:
                identity.delete_user(user.user_id)
            except Exception:
                logger.warning(
                    "failed to delete partially provisioned invite user", exc_info=True
                )
            raise _AuthInvitationFailure(
                500,
                1007,
                "failed to finalise invited account",
                str(exc),
            ) from exc

        try:
            invitation_service.accept_by_token(token, user.user_id)
        except Exception as exc:
            try:
                identity.update_user_tenant(user, 0)
            except Exception:
                logger.error(
                    "failed to restore tenantless user after invite race", exc_info=True
                )
                try:
                    identity.delete_user(user.user_id)
                except Exception:
                    logger.error(
                        "failed to delete half-provisioned invite user", exc_info=True
                    )
            raise _AuthInvitationFailure(
                410,
                1003,
                "invitation link is no longer valid; please log in to your new account",
            ) from exc

        try:
            access_token, refresh_token = identity.generate_tokens(user)
        except Exception as exc:
            raise _AuthInvitationFailure(
                500, 1007, "token generation failed", str(exc)
            ) from exc

        try:
            tenant = identity.get_tenant_auth_payload(
                invitation.tenant_id, invitation.role
            )
        except Exception:
            tenant = None
        try:
            tenant_name = identity.get_tenant_name(invitation.tenant_id) or ""
        except Exception:
            tenant_name = ""
        return {
            "success": True,
            "message": "Registration successful",
            "user": _public_user(user),
            "active_tenant": tenant,
            "memberships": [
                {
                    "tenant_id": invitation.tenant_id,
                    "tenant_name": tenant_name,
                    "role": invitation.role,
                }
            ],
            "token": access_token,
            "refresh_token": refresh_token,
        }

    return router


__all__ = [
    "AuthInvitationIdentity",
    "AuthRegistrationUser",
    "create_auth_invitation_router",
]
