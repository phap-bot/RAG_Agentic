"""HTTP adapter for creating tenant share-link invitations."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import re
from typing import Any, Callable, Mapping, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.tenant_invitation import TenantInvitation
from rag_agentic.application.tenant_invitation_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    TenantInvitationService,
    TenantMembershipActor,
)
from rag_agentic.transport.tenant_members import TenantMemberPrincipal, TenantMemberUser

logger = logging.getLogger(__name__)
_TENANT_ID = re.compile(r"\+?[0-9]+\Z")
_UINT64_MAX = (1 << 64) - 1


class TenantInvitationUserLookup(Protocol):
    def get_users_by_ids(
        self, user_ids: list[str]
    ) -> Mapping[str, TenantMemberUser | None]: ...


class _TenantInviteLinkFailure(RuntimeError):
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


class _TenantInviteLinkRoute(APIRoute):
    """Return the Go-compatible error envelope for invite-link failures."""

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
            except _TenantInviteLinkFailure as exc:
                return _error_response(
                    exc.status_code, exc.error_code, exc.message, exc.details
                )
            except Exception:
                logger.exception(
                    "tenant invite-link request failed path=%s", request.url.path
                )
                return _error_response(500, 1007, "failed to create share link")

        return handle


@dataclass(frozen=True, slots=True)
class _InviteLinkUser:
    email: str
    username: str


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


def _invitation_payload(
    invitation: TenantInvitation,
    invite_url: str,
    inviter: _InviteLinkUser | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": invitation.id,
        "tenant_id": invitation.tenant_id,
        "invitee_user_id": invitation.invitee_user_id,
        "role": invitation.role,
        "status": invitation.status,
        "expires_at": invitation.expires_at,
        "created_at": invitation.created_at,
        "invite_url": invite_url,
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
    if inviter is not None:
        payload["inviter_email"] = inviter.email
        payload["inviter_name"] = inviter.username
    return payload


def create_tenant_invite_link_router(
    invitation_service: TenantInvitationService,
    user_lookup: TenantInvitationUserLookup,
    *,
    principal_dependency: Callable[..., TenantMemberPrincipal],
    frontend_base_url: str | None = None,
) -> APIRouter:
    """Create the Owner-gated share-link endpoint under a host API prefix."""
    router = APIRouter(route_class=_TenantInviteLinkRoute)

    @router.post("/tenants/{tenant_id}/invite-links", status_code=201)
    async def create_invite_link(
        tenant_id: str,
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise _TenantInviteLinkFailure(401, 1001, "workspace context missing")
        if not _TENANT_ID.fullmatch(tenant_id) or len(tenant_id.lstrip("+")) > 20:
            raise _TenantInviteLinkFailure(
                400, 1010, "workspace id must be a positive integer"
            )
        requested_tenant_id = int(tenant_id, 10)
        if requested_tenant_id <= 0 or requested_tenant_id > _UINT64_MAX:
            raise _TenantInviteLinkFailure(
                400, 1010, "workspace id must be a positive integer"
            )
        if (
            requested_tenant_id != principal.tenant_id
            and not principal.cross_tenant_superuser
        ):
            raise _TenantInviteLinkFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if not principal.can_manage_members:
            raise _TenantInviteLinkFailure(403, 1002, "workspace owner access required")

        try:
            body = await request.json()
        except Exception as exc:
            raise _TenantInviteLinkFailure(
                400, 1010, "invalid request body", str(exc)
            ) from exc
        if not isinstance(body, dict):
            raise _TenantInviteLinkFailure(
                400, 1010, "invalid request body", "request body must be a JSON object"
            )
        role = body.get("role")
        if not isinstance(role, str) or not role:
            raise _TenantInviteLinkFailure(
                400, 1010, "invalid request body", "role is required"
            )
        if role not in {"owner", "admin", "contributor", "viewer"}:
            raise _TenantInviteLinkFailure(
                400,
                1010,
                "role must be one of owner/admin/contributor/viewer",
            )
        message = body.get("message", "")
        if not isinstance(message, str):
            raise _TenantInviteLinkFailure(
                400, 1010, "invalid request body", "message must be a string"
            )

        invited_by = principal.user_id or None
        if invited_by and invited_by.startswith("system-") and invited_by[7:].isdigit():
            invited_by = None
        actor = TenantMembershipActor(
            user_id=invited_by or "",
            role=principal.actor_role,
            api_key_scoped=principal.api_key_scoped,
        )
        try:
            invitation, token = invitation_service.create_share_link(
                requested_tenant_id,
                role,
                invited_by,
                message,
                actor=actor,
            )
        except APIKeyCannotAssignOwnerError as exc:
            raise _TenantInviteLinkFailure(403, 1002, str(exc)) from exc
        except InvalidTenantRoleError as exc:
            raise _TenantInviteLinkFailure(400, 1010, str(exc)) from exc
        except Exception as exc:
            raise _TenantInviteLinkFailure(
                500, 1007, "failed to create share link", str(exc)
            ) from exc

        base_url = frontend_base_url
        if base_url is None or not base_url.strip():
            base_url = os.environ.get("FRONTEND_BASE_URL", "")
        invite_url = f"{base_url.strip().rstrip('/')}/register?token={token}"

        inviter = None
        if invited_by:
            try:
                users = user_lookup.get_users_by_ids([invited_by])
                user = users.get(invited_by)
                if user is not None:
                    inviter = _InviteLinkUser(user.email, user.username)
            except Exception:
                logger.warning(
                    "invite-link inviter lookup failed user_id=%s", invited_by
                )
        return {
            "success": True,
            "data": _invitation_payload(invitation, invite_url, inviter),
        }

    return router


__all__ = ["TenantInvitationUserLookup", "create_tenant_invite_link_router"]
