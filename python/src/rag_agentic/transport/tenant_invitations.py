"""HTTP adapters for tenant invitation management and inbox actions."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any, Callable, Mapping, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.tenant_invitation import (
    PendingInvitationExistsError,
    TenantInvitation,
    TenantInvitationExpiredError,
    TenantInvitationForbiddenError,
    TenantInvitationNotFoundError,
    TenantInvitationNotPendingError,
    TenantInvitationTokenInvalidError,
)
from rag_agentic.application.tenant_invitation_service import (
    APIKeyCannotAssignOwnerError,
    AlreadyActiveTenantMemberError,
    InvalidTenantRoleError,
    TenantInvitationService,
    TenantMembershipActor,
)
from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    MembershipAlreadyExistsError,
)
from rag_agentic.transport.tenant_members import TenantMemberPrincipal, _is_email

logger = logging.getLogger(__name__)
_UINT64_MAX = (1 << 64) - 1
_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_ROLES = {"owner", "admin", "contributor", "viewer"}


@dataclass(frozen=True, slots=True)
class TenantInvitationUser:
    user_id: str
    email: str
    username: str
    avatar: str = ""
    tenant_id: int = 0


class TenantInvitationUserNotFoundError(LookupError):
    """No registered user has the requested email address."""


class TenantInvitationIdentity(Protocol):
    def get_user_by_email(self, email: str) -> TenantInvitationUser: ...

    def get_user_by_id(self, user_id: str) -> TenantInvitationUser | None: ...

    def get_users_by_ids(
        self, user_ids: list[str]
    ) -> Mapping[str, TenantInvitationUser | None]: ...

    def update_user_tenant(self, user_id: str, tenant_id: int) -> None: ...

    def get_tenants_by_ids(self, tenant_ids: list[int]) -> Mapping[int, str]: ...

    def get_tenant_name(self, tenant_id: int) -> str: ...


class TenantInvitationMemberships(Protocol):
    def add_member(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        invited_by: str | None = None,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantMembership: ...


class _InvitationFailure(RuntimeError):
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


class _TenantInvitationRoute(APIRoute):
    """Translate application failures into the shared Go API envelope."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                code = {400: 1000, 401: 1001, 403: 1002}.get(exc.status_code, 1007)
                message = (
                    exc.detail if isinstance(exc.detail, str) else "Request failed"
                )
                return _error_response(exc.status_code, code, message)
            except _InvitationFailure as exc:
                return _error_response(
                    exc.status_code, exc.error_code, exc.message, exc.details
                )
            except Exception:
                logger.exception(
                    "tenant invitation request failed path=%s", request.url.path
                )
                return _error_response(500, 1007, "tenant invitation request failed")

        return handle


def _error_response(
    status_code: int, code: int, message: str, details: str | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "error": {"code": code, "message": message, "details": details},
        },
    )


def _tenant_id(raw: str) -> int:
    if not re.fullmatch(r"\+?[0-9]+", raw) or len(raw.lstrip("+")) > 20:
        raise _InvitationFailure(400, 1010, "workspace id must be a positive integer")
    value = int(raw, 10)
    if value <= 0 or value > _UINT64_MAX:
        raise _InvitationFailure(400, 1010, "workspace id must be a positive integer")
    return value


def _invitation_id(raw: str) -> int:
    if not _INTEGER.fullmatch(raw) or len(raw.lstrip("+-")) > 20:
        raise _InvitationFailure(400, 1010, "invitation id must be a positive integer")
    value = int(raw, 10)
    if value <= 0 or value > _UINT64_MAX:
        raise _InvitationFailure(400, 1010, "invitation id must be a positive integer")
    return value


def _pagination(request: Request) -> tuple[int, int]:
    def parse(key: str, default: int, maximum: int) -> int:
        raw = request.query_params.get(key, "").strip()
        if not raw:
            return default
        if not _INTEGER.fullmatch(raw) or len(raw.lstrip("+-")) > 19:
            raise _InvitationFailure(400, 1010, f"{key} must be a positive integer")
        value = int(raw, 10)
        if value < 1:
            raise _InvitationFailure(400, 1010, f"{key} must be a positive integer")
        return min(value, maximum)

    return parse("page", 1, (1 << 31) - 1), parse("page_size", 20, 100)


def _human_actor_id(user_id: str) -> str | None:
    if re.fullmatch(r"system-[0-9]+", user_id):
        return None
    return user_id or None


def _actor(principal: TenantMemberPrincipal) -> TenantMembershipActor:
    return TenantMembershipActor(
        user_id=_human_actor_id(principal.user_id) or "",
        role=principal.actor_role,
        api_key_scoped=principal.api_key_scoped,
    )


def _project_invitation(
    invitation: TenantInvitation,
    users: Mapping[str, TenantInvitationUser | None],
    tenants: Mapping[int, str],
    *,
    invite_url: str = "",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": invitation.id,
        "tenant_id": invitation.tenant_id,
        "invitee_user_id": invitation.invitee_user_id,
        "role": invitation.role,
        "status": invitation.status,
        "expires_at": invitation.expires_at,
        "created_at": invitation.created_at,
        "is_share_link": invitation.invitee_user_id == "",
    }
    if invitation.invited_by:
        payload["invited_by"] = invitation.invited_by
    if invitation.message:
        payload["message"] = invitation.message
    if invitation.responded_at is not None:
        payload["responded_at"] = invitation.responded_at
    if invitation.accepted_count:
        payload["accepted_count"] = invitation.accepted_count
    if invite_url:
        payload["invite_url"] = invite_url
    if invitation.tenant_id in tenants:
        payload["tenant_name"] = tenants[invitation.tenant_id]
    invitee = users.get(invitation.invitee_user_id)
    if invitee is not None:
        payload["invitee_email"] = invitee.email
        payload["invitee_name"] = invitee.username
    if invitation.invited_by:
        inviter = users.get(invitation.invited_by)
        if inviter is not None:
            payload["inviter_email"] = inviter.email
            payload["inviter_name"] = inviter.username
    return payload


def _membership_payload(member: TenantMembership) -> dict[str, Any]:
    return {
        "tenant_id": member.tenant_id,
        "role": member.role,
        "status": member.status,
        "joined_at": member.joined_at,
    }


def _invite_url(token: str, configured_base_url: str | None) -> str:
    base_url = configured_base_url
    if base_url is None or not base_url.strip():
        base_url = os.environ.get("FRONTEND_BASE_URL", "")
    return f"{base_url.strip().rstrip('/')}/register?token={token}"


def create_tenant_invitation_router(
    invitation_service: TenantInvitationService,
    identity: TenantInvitationIdentity,
    *,
    principal_dependency: Callable[..., TenantMemberPrincipal],
    membership_service: TenantInvitationMemberships | None = None,
    auto_accept_enabled: Callable[[], bool] | bool = False,
    frontend_base_url: str | None = None,
) -> APIRouter:
    """Create tenant invitation and authenticated inbox routes."""
    router = APIRouter(route_class=_TenantInvitationRoute)

    def tenant_scope(
        principal: TenantMemberPrincipal, raw_tenant_id: str, *, manage: bool
    ) -> int:
        if principal.tenant_id <= 0:
            raise _InvitationFailure(401, 1001, "workspace context missing")
        requested = _tenant_id(raw_tenant_id)
        if requested != principal.tenant_id and not principal.cross_tenant_superuser:
            raise _InvitationFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if manage and not principal.can_manage_members:
            raise _InvitationFailure(403, 1002, "workspace owner access required")
        if not manage and not principal.can_view_members:
            raise _InvitationFailure(403, 1002, "workspace viewer access required")
        return requested

    def require_caller(principal: TenantMemberPrincipal) -> str:
        if not principal.user_id:
            raise _InvitationFailure(401, 1001, "caller user id missing from context")
        return principal.user_id

    def hydrate_users(
        rows: list[TenantInvitation],
    ) -> Mapping[str, TenantInvitationUser | None]:
        ids = {
            user_id
            for row in rows
            for user_id in (row.invitee_user_id, row.invited_by or "")
            if user_id
        }
        if not ids:
            return {}
        try:
            return identity.get_users_by_ids(sorted(ids))
        except Exception:
            logger.warning("tenant invitation user hydration failed", exc_info=True)
            return {}

    def maybe_set_home_tenant(user_id: str, tenant_id: int) -> None:
        try:
            user = identity.get_user_by_id(user_id)
        except Exception:
            return
        if user is None or user.tenant_id != 0:
            return
        try:
            identity.update_user_tenant(user_id, tenant_id)
        except Exception as exc:
            raise _InvitationFailure(
                500,
                1007,
                "invitation accepted but default workspace update failed",
                str(exc),
            ) from exc

    @router.get("/tenants/{tenant_id}/invitations")
    async def list_tenant_invitations(
        tenant_id: str,
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        requested_tenant = tenant_scope(principal, tenant_id, manage=False)
        include_terminal = (
            request.query_params.get("include_terminal", "").lower() == "true"
        )
        page, page_size = _pagination(request)
        try:
            rows, total = invitation_service.list_tenant_invitations_page(
                requested_tenant, include_terminal, page, page_size
            )
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to list invitations", str(exc)
            ) from exc
        users = hydrate_users(rows)
        show_links = principal.actor_role == "owner"
        invitations = []
        for row in rows:
            link = (
                _invite_url(row.token, frontend_base_url)
                if show_links and row.status == "pending" and row.token
                else ""
            )
            invitations.append(_project_invitation(row, users, {}, invite_url=link))
        return {
            "success": True,
            "data": {
                "invitations": invitations,
                "total": total,
                "page": page,
                "page_size": page_size,
            },
        }

    @router.post("/tenants/{tenant_id}/invitations", status_code=201)
    async def create_invitation(
        tenant_id: str,
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        requested_tenant = tenant_scope(principal, tenant_id, manage=True)
        try:
            body = await request.json()
        except Exception as exc:
            raise _InvitationFailure(
                400, 1010, "invalid request body", str(exc)
            ) from exc
        if not isinstance(body, dict):
            raise _InvitationFailure(
                400, 1010, "invalid request body", "request body must be a JSON object"
            )
        email = body.get("email")
        role = body.get("role")
        message = body.get("message", "")
        if not isinstance(email, str) or not _is_email(email.strip()):
            raise _InvitationFailure(
                400, 1010, "invalid request body", "email must be valid"
            )
        if not isinstance(role, str) or not role:
            raise _InvitationFailure(
                400, 1010, "invalid request body", "role is required"
            )
        if role not in _ROLES:
            raise _InvitationFailure(
                400,
                1010,
                "role must be one of owner/admin/contributor/viewer",
            )
        if not isinstance(message, str):
            raise _InvitationFailure(
                400, 1010, "invalid request body", "message must be a string"
            )
        try:
            user = identity.get_user_by_email(email.strip())
        except TenantInvitationUserNotFoundError as exc:
            raise _InvitationFailure(
                404,
                1003,
                "user with this email is not registered; ask them to sign up first",
            ) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to look up user", str(exc)
            ) from exc

        invited_by = _human_actor_id(principal.user_id)
        actor = _actor(principal)
        enabled = (
            auto_accept_enabled()
            if callable(auto_accept_enabled)
            else auto_accept_enabled
        )
        if enabled:
            if membership_service is None:
                raise _InvitationFailure(500, 1007, "failed to add member")
            try:
                member = membership_service.add_member(
                    user.user_id,
                    requested_tenant,
                    role,
                    invited_by,
                    actor=actor,
                )
            except InvalidTenantRoleError as exc:
                raise _InvitationFailure(400, 1010, str(exc)) from exc
            except APIKeyCannotAssignOwnerError as exc:
                raise _InvitationFailure(403, 1002, str(exc)) from exc
            except MembershipAlreadyExistsError as exc:
                raise _InvitationFailure(409, 1005, str(exc)) from exc
            except Exception as exc:
                raise _InvitationFailure(
                    500, 1007, "failed to add member", str(exc)
                ) from exc
            try:
                invitation_service.mark_pending_accepted_if_exists(
                    requested_tenant, user.user_id
                )
            except Exception:
                logger.warning(
                    "auto-accept invitation reconciliation failed", exc_info=True
                )
            if user.tenant_id == 0:
                try:
                    identity.update_user_tenant(user.user_id, requested_tenant)
                except Exception as exc:
                    raise _InvitationFailure(
                        500,
                        1007,
                        "member added but default workspace update failed",
                        str(exc),
                    ) from exc
            result: dict[str, Any] = {
                "user_id": member.user_id,
                "email": user.email,
                "username": user.username,
                "role": member.role,
                "status": member.status,
                "joined_at": member.joined_at,
            }
            if user.avatar:
                result["avatar"] = user.avatar
            if member.invited_by:
                result["invited_by"] = member.invited_by
            return {"success": True, "data": result}

        try:
            invitation = invitation_service.create(
                requested_tenant,
                user.user_id,
                role,
                invited_by,
                message,
                actor=actor,
            )
        except InvalidTenantRoleError as exc:
            raise _InvitationFailure(400, 1010, str(exc)) from exc
        except APIKeyCannotAssignOwnerError as exc:
            raise _InvitationFailure(403, 1002, str(exc)) from exc
        except (
            AlreadyActiveTenantMemberError,
            PendingInvitationExistsError,
        ) as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to create invitation", str(exc)
            ) from exc
        users: dict[str, TenantInvitationUser] = {user.user_id: user}
        if invited_by:
            try:
                inviter = identity.get_user_by_id(invited_by)
                if inviter is not None:
                    users[invited_by] = inviter
            except Exception:
                logger.debug("invitation inviter lookup failed", exc_info=True)
        return {"success": True, "data": _project_invitation(invitation, users, {})}

    @router.delete("/tenants/{tenant_id}/invitations/{invitation_id}")
    async def revoke_invitation(
        tenant_id: str,
        invitation_id: str,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        requested_tenant = tenant_scope(principal, tenant_id, manage=True)
        row_id = _invitation_id(invitation_id)
        try:
            invitation = invitation_service.get_by_id(row_id)
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to load invitation", str(exc)
            ) from exc
        if invitation is None or invitation.tenant_id != requested_tenant:
            raise _InvitationFailure(404, 1003, "invitation not found")
        try:
            invitation_service.revoke(row_id, actor=_actor(principal))
        except TenantInvitationNotFoundError as exc:
            raise _InvitationFailure(404, 1003, "invitation not found") from exc
        except TenantInvitationNotPendingError as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to revoke invitation", str(exc)
            ) from exc
        return {"success": True}

    @router.get("/me/invitations")
    async def list_my_invitations(
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        caller = require_caller(principal)
        include_terminal = (
            request.query_params.get("include_terminal", "").lower() == "true"
        )
        try:
            rows = invitation_service.list_by_invitee(caller, include_terminal)
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to list invitations", str(exc)
            ) from exc
        users = hydrate_users(rows)
        tenants: Mapping[int, str] = {}
        tenant_ids = sorted({row.tenant_id for row in rows})
        if tenant_ids:
            try:
                tenants = identity.get_tenants_by_ids(tenant_ids)
            except Exception:
                logger.warning("invitation tenant hydration failed", exc_info=True)
        invitations = [_project_invitation(row, users, tenants) for row in rows]
        return {
            "success": True,
            "data": {"invitations": invitations, "total": len(invitations)},
        }

    @router.get("/me/invitations/pending-count")
    async def count_my_pending_invitations(
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        caller = require_caller(principal)
        try:
            count = invitation_service.count_pending_by_invitee(caller)
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to count pending invitations", str(exc)
            ) from exc
        return {"success": True, "data": {"pending_count": count}}

    @router.post("/me/invitations/{invitation_id}/accept")
    async def accept_my_invitation(
        invitation_id: str,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        caller = require_caller(principal)
        row_id = _invitation_id(invitation_id)
        try:
            member = invitation_service.accept(row_id, caller, actor=_actor(principal))
        except TenantInvitationNotFoundError as exc:
            raise _InvitationFailure(404, 1003, "invitation not found") from exc
        except TenantInvitationForbiddenError as exc:
            raise _InvitationFailure(403, 1002, str(exc)) from exc
        except TenantInvitationNotPendingError as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except TenantInvitationExpiredError as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to accept invitation", str(exc)
            ) from exc
        maybe_set_home_tenant(caller, member.tenant_id)
        return {"success": True, "data": {"membership": _membership_payload(member)}}

    @router.post("/me/invitations/{invitation_id}/decline")
    async def decline_my_invitation(
        invitation_id: str,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        caller = require_caller(principal)
        row_id = _invitation_id(invitation_id)
        try:
            invitation_service.decline(row_id, caller, actor=_actor(principal))
        except TenantInvitationNotFoundError as exc:
            raise _InvitationFailure(404, 1003, "invitation not found") from exc
        except TenantInvitationForbiddenError as exc:
            raise _InvitationFailure(403, 1002, str(exc)) from exc
        except TenantInvitationNotPendingError as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except TenantInvitationExpiredError as exc:
            raise _InvitationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to decline invitation", str(exc)
            ) from exc
        return {"success": True}

    @router.post("/me/invitations/accept-by-token")
    async def accept_my_invitation_by_token(
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        caller = require_caller(principal)
        try:
            body = await request.json()
        except Exception as exc:
            raise _InvitationFailure(400, 1010, "token is required", str(exc)) from exc
        token = body.get("token", "") if isinstance(body, dict) else ""
        if not isinstance(token, str) or not token.strip():
            raise _InvitationFailure(400, 1010, "token is required")
        try:
            member = invitation_service.accept_by_token(
                token.strip(), caller, actor=_actor(principal)
            )
        except TenantInvitationTokenInvalidError as exc:
            raise _InvitationFailure(
                410,
                1003,
                "invitation link is invalid or has been revoked",
            ) from exc
        except Exception as exc:
            raise _InvitationFailure(
                500, 1007, "failed to accept invitation", str(exc)
            ) from exc
        maybe_set_home_tenant(caller, member.tenant_id)
        try:
            tenant_name = identity.get_tenant_name(member.tenant_id)
        except Exception:
            tenant_name = ""
        return {
            "success": True,
            "data": {
                "membership": _membership_payload(member),
                "tenant_name": tenant_name,
            },
        }

    return router


__all__ = [
    "TenantInvitationIdentity",
    "TenantInvitationMemberships",
    "TenantInvitationUser",
    "TenantInvitationUserNotFoundError",
    "create_tenant_invitation_router",
]
