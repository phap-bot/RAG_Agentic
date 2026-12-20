"""HTTP adapter for listing tenant memberships."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Any, Callable, Mapping, Protocol

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.tenant_membership import TenantMembership
from rag_agentic.application.tenant_membership_service import (
    APIKeyCannotAssignOwnerError,
    InvalidTenantRoleError,
    LastActiveOwnerError,
    MembershipAlreadyExistsError,
    TenantMembershipActor,
    TenantMembershipNotFoundError,
)

logger = logging.getLogger(__name__)
_POSITIVE_OR_SIGNED_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_UINT64_MAX = (1 << 64) - 1
_INT64_MAX = (1 << 63) - 1
_DEFAULT_PAGE = 1
_DEFAULT_PAGE_SIZE = 20
_MAX_PAGE_SIZE = 100


class _TenantMemberServiceFailure(RuntimeError):
    def __init__(self, cause: Exception) -> None:
        super().__init__("failed to list members")
        self.details = str(cause)


class _TenantMemberOperationFailure(RuntimeError):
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


class _TenantMemberRoute(APIRoute):
    """Translate errors to the Go-compatible API envelope."""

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
            except _TenantMemberServiceFailure as exc:
                return _error_response(500, 1007, "failed to list members", exc.details)
            except _TenantMemberOperationFailure as exc:
                return _error_response(
                    exc.status_code,
                    exc.error_code,
                    exc.message,
                    exc.details,
                )
            except Exception:
                message = (
                    "failed to add member"
                    if request.method == "POST"
                    else "failed to list members"
                )
                logger.exception(
                    "tenant member request failed path=%s", request.url.path
                )
                return _error_response(500, 1007, message)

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


@dataclass(frozen=True, slots=True)
class TenantMemberPrincipal:
    """Trusted host authorization result for tenant membership operations.

    The host resolves active membership and endpoint role access, including
    API-key capability/full-access rules. The adapter checks path-tenant
    matching and permits a mismatch only for a trusted cross-tenant superuser.
    """

    tenant_id: int
    can_view_members: bool
    cross_tenant_superuser: bool = False
    api_key_scoped: bool = False
    can_manage_members: bool = False
    user_id: str = ""
    actor_role: str = ""


@dataclass(frozen=True, slots=True)
class TenantMemberUser:
    email: str
    username: str
    avatar: str = ""


@dataclass(frozen=True, slots=True)
class TenantMemberAccount:
    user_id: str
    email: str
    username: str
    avatar: str = ""


class TenantMemberUserNotFoundError(LookupError):
    """The email does not belong to a registered user."""


class TenantMemberService(Protocol):
    def list_members_page(
        self, tenant_id: int, query: str, page: int, page_size: int
    ) -> tuple[list[TenantMembership], int]: ...

    def add_member(
        self,
        user_id: str,
        tenant_id: int,
        role: str,
        invited_by: str | None = None,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> TenantMembership: ...

    def update_role(
        self,
        user_id: str,
        tenant_id: int,
        new_role: str,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None: ...

    def remove_member(
        self,
        user_id: str,
        tenant_id: int,
        *,
        actor: TenantMembershipActor | None = None,
    ) -> None: ...


class TenantMemberUserLookup(Protocol):
    def get_users_by_ids(
        self, user_ids: list[str]
    ) -> Mapping[str, TenantMemberUser | None]: ...

    def get_user_by_email(self, email: str) -> TenantMemberAccount: ...


def _query_values(request: Request, name: str) -> str | None:
    values = request.query_params.getlist(name)
    return values[0] if values else None


def _parse_integer(raw: str | None, *, default: int, error_message: str) -> int:
    value = "" if raw is None else raw.strip()
    if not value:
        return default
    if not _POSITIVE_OR_SIGNED_INTEGER.fullmatch(value) or len(value.lstrip("+-")) > 19:
        raise HTTPException(status_code=400, detail=error_message)
    try:
        return int(value, 10)
    except ValueError:
        raise HTTPException(status_code=400, detail=error_message) from None


def _tenant_id(raw: str) -> int:
    value = raw.strip()
    if not _POSITIVE_OR_SIGNED_INTEGER.fullmatch(value) or len(value.lstrip("+")) > 20:
        raise HTTPException(
            status_code=400, detail="workspace id must be a positive integer"
        )
    tenant_id = int(value, 10)
    if tenant_id <= 0 or tenant_id > _UINT64_MAX:
        raise HTTPException(
            status_code=400, detail="workspace id must be a positive integer"
        )
    return tenant_id


def _tenant_id_for_add(raw: str) -> int:
    value = raw.strip()
    if not _POSITIVE_OR_SIGNED_INTEGER.fullmatch(value) or len(value.lstrip("+")) > 20:
        raise _TenantMemberOperationFailure(
            400, 1010, "workspace id must be a positive integer"
        )
    tenant_id = int(value, 10)
    if tenant_id <= 0 or tenant_id > _UINT64_MAX:
        raise _TenantMemberOperationFailure(
            400, 1010, "workspace id must be a positive integer"
        )
    return tenant_id


def _pagination(request: Request) -> tuple[int, int]:
    page_error = "page must be a positive integer"
    page = _parse_integer(
        _query_values(request, "page"),
        default=_DEFAULT_PAGE,
        error_message=page_error,
    )
    if page < 1 or page > _INT64_MAX:
        raise HTTPException(status_code=400, detail=page_error)
    page_size_error = f"page_size must be between 1 and {_MAX_PAGE_SIZE}"
    page_size = _parse_integer(
        _query_values(request, "page_size"),
        default=_DEFAULT_PAGE_SIZE,
        error_message=page_size_error,
    )
    if page_size < 1 or page_size > _MAX_PAGE_SIZE:
        raise HTTPException(status_code=400, detail=page_size_error)
    return page, page_size


def _member_payload(
    member: TenantMembership,
    user: TenantMemberUser | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "user_id": member.user_id,
        "email": user.email if user is not None else "",
        "username": user.username if user is not None else "",
        "role": member.role,
        "status": member.status,
        "joined_at": member.joined_at,
    }
    if user is not None and user.avatar:
        payload["avatar"] = user.avatar
    if member.invited_by is not None:
        payload["invited_by"] = member.invited_by
    return payload


def _is_email(value: str) -> bool:
    if len(value) > 254 or any(character.isspace() for character in value):
        return False
    local, separator, domain = value.rpartition("@")
    if (
        not separator
        or not local
        or len(local) > 64
        or not domain
        or value.count("@") != 1
    ):
        return False
    local_characters = set(".!#$%&'*+/=?^_`{|}~-")
    if any(
        not (character.isascii() and character.isalnum())
        and character not in local_characters
        for character in local
    ):
        return False
    if domain.startswith(".") or domain.endswith(".") or "." not in domain:
        return False
    return all(
        label
        and len(label) <= 63
        and not label.startswith("-")
        and not label.endswith("-")
        and all(character.isalnum() or character == "-" for character in label)
        for label in domain.split(".")
    )


def _human_actor_id(user_id: str) -> str | None:
    if re.fullmatch(r"system-[0-9]+", user_id):
        return None
    return user_id or None


def create_tenant_member_router(
    member_service: TenantMemberService,
    user_lookup: TenantMemberUserLookup,
    *,
    principal_dependency: Callable[..., TenantMemberPrincipal],
) -> APIRouter:
    """Create tenant roster routes under a host-selected API prefix."""
    router = APIRouter(route_class=_TenantMemberRoute)

    @router.get("/tenants/{tenant_id}/members")
    @router.get("/tenants/current/members")
    async def list_members(
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
        tenant_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise HTTPException(status_code=401, detail="workspace context missing")
        is_current_workspace = request.url.path.endswith("/tenants/current/members")
        if is_current_workspace:
            if principal.api_key_scoped:
                raise HTTPException(
                    status_code=403, detail="current workspace requires a user session"
                )
            requested_tenant_id = principal.tenant_id
        else:
            if tenant_id is None:
                raise HTTPException(
                    status_code=400,
                    detail="workspace id must be a positive integer",
                )
            requested_tenant_id = _tenant_id(tenant_id)
            if (
                requested_tenant_id != principal.tenant_id
                and not principal.cross_tenant_superuser
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Access denied: URL workspace does not match the active workspace",
                )
        if not principal.can_view_members:
            raise HTTPException(
                status_code=403, detail="workspace viewer access required"
            )

        page, page_size = _pagination(request)
        query = (_query_values(request, "q") or "").strip()
        try:
            members, total = member_service.list_members_page(
                requested_tenant_id, query, page, page_size
            )
        except Exception as exc:
            raise _TenantMemberServiceFailure(exc) from exc

        users_by_id: Mapping[str, TenantMemberUser | None] = {}
        try:
            lookup_result = user_lookup.get_users_by_ids(
                [member.user_id for member in members]
            )
            if lookup_result is not None:
                users_by_id = lookup_result
        except Exception:
            logger.warning(
                "tenant member batch user lookup failed tenant=%s", requested_tenant_id
            )
        return {
            "success": True,
            "data": {
                "members": [
                    _member_payload(member, users_by_id.get(member.user_id))
                    for member in members
                ],
                "total": total,
                "page": page,
                "page_size": page_size,
            },
        }

    @router.post("/tenants/{tenant_id}/members", status_code=201)
    async def add_member(
        tenant_id: str,
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise _TenantMemberOperationFailure(401, 1001, "workspace context missing")
        requested_tenant_id = _tenant_id_for_add(tenant_id)
        if (
            requested_tenant_id != principal.tenant_id
            and not principal.cross_tenant_superuser
        ):
            raise _TenantMemberOperationFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if not principal.can_manage_members:
            raise _TenantMemberOperationFailure(
                403, 1002, "workspace owner access required"
            )

        try:
            payload = await request.json()
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", str(exc)
            ) from exc
        if not isinstance(payload, dict):
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", "request body must be a JSON object"
            )
        email = payload.get("email")
        role = payload.get("role")
        if not isinstance(email, str) or not _is_email(email):
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", "email must be a valid email address"
            )
        if not isinstance(role, str) or not role:
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", "role is required"
            )
        if role not in {"owner", "admin", "contributor", "viewer"}:
            raise _TenantMemberOperationFailure(
                400,
                1010,
                "role must be one of owner/admin/contributor/viewer",
            )

        try:
            user = user_lookup.get_user_by_email(email.strip())
        except TenantMemberUserNotFoundError as exc:
            raise _TenantMemberOperationFailure(
                404,
                1003,
                "user with this email is not registered; ask them to sign up first",
            ) from exc
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                500, 1007, "failed to look up user", str(exc)
            ) from exc

        actor_id = _human_actor_id(principal.user_id)
        invited_by = actor_id
        actor = TenantMembershipActor(
            user_id=actor_id or "",
            role=principal.actor_role,
            api_key_scoped=principal.api_key_scoped,
        )
        try:
            member = member_service.add_member(
                user.user_id,
                requested_tenant_id,
                role,
                invited_by,
                actor=actor,
            )
        except InvalidTenantRoleError as exc:
            raise _TenantMemberOperationFailure(400, 1010, str(exc)) from exc
        except APIKeyCannotAssignOwnerError as exc:
            raise _TenantMemberOperationFailure(403, 1002, str(exc)) from exc
        except MembershipAlreadyExistsError as exc:
            raise _TenantMemberOperationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                500, 1007, "failed to add member", str(exc)
            ) from exc

        return {
            "success": True,
            "data": _member_payload(
                member,
                TenantMemberUser(user.email, user.username, user.avatar),
            ),
        }

    @router.put("/tenants/{tenant_id}/members/{user_id}")
    async def update_member_role(
        tenant_id: str,
        user_id: str,
        request: Request,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise _TenantMemberOperationFailure(401, 1001, "workspace context missing")
        requested_tenant_id = _tenant_id_for_add(tenant_id)
        if (
            requested_tenant_id != principal.tenant_id
            and not principal.cross_tenant_superuser
        ):
            raise _TenantMemberOperationFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if not principal.can_manage_members:
            raise _TenantMemberOperationFailure(
                403, 1002, "workspace owner access required"
            )
        target_user_id = user_id.strip()
        if not target_user_id:
            raise _TenantMemberOperationFailure(400, 1010, "user_id is required")

        try:
            payload = await request.json()
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", str(exc)
            ) from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("role"), str):
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", "role is required"
            )
        new_role = payload["role"]
        if not new_role:
            raise _TenantMemberOperationFailure(
                400, 1010, "invalid request body", "role is required"
            )
        if new_role not in {"owner", "admin", "contributor", "viewer"}:
            raise _TenantMemberOperationFailure(
                400,
                1010,
                "role must be one of owner/admin/contributor/viewer",
            )

        actor_id = _human_actor_id(principal.user_id)
        actor = TenantMembershipActor(
            user_id=actor_id or "",
            role=principal.actor_role,
            api_key_scoped=principal.api_key_scoped,
        )
        try:
            member_service.update_role(
                target_user_id,
                requested_tenant_id,
                new_role,
                actor=actor,
            )
        except TenantMembershipNotFoundError as exc:
            raise _TenantMemberOperationFailure(
                404, 1003, "membership not found"
            ) from exc
        except LastActiveOwnerError as exc:
            raise _TenantMemberOperationFailure(409, 1005, str(exc)) from exc
        except InvalidTenantRoleError as exc:
            raise _TenantMemberOperationFailure(400, 1010, str(exc)) from exc
        except APIKeyCannotAssignOwnerError as exc:
            raise _TenantMemberOperationFailure(403, 1002, str(exc)) from exc
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                500, 1007, "failed to update member role", str(exc)
            ) from exc

        return {"success": True}

    @router.delete("/tenants/{tenant_id}/members/{user_id}")
    async def remove_member(
        tenant_id: str,
        user_id: str,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise _TenantMemberOperationFailure(401, 1001, "workspace context missing")
        requested_tenant_id = _tenant_id_for_add(tenant_id)
        if (
            requested_tenant_id != principal.tenant_id
            and not principal.cross_tenant_superuser
        ):
            raise _TenantMemberOperationFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if not principal.can_manage_members:
            raise _TenantMemberOperationFailure(
                403, 1002, "workspace owner access required"
            )
        target_user_id = user_id.strip()
        if not target_user_id:
            raise _TenantMemberOperationFailure(400, 1010, "user_id is required")

        actor_id = _human_actor_id(principal.user_id)
        actor = TenantMembershipActor(
            user_id=actor_id or "",
            role=principal.actor_role,
            api_key_scoped=principal.api_key_scoped,
        )
        try:
            member_service.remove_member(
                target_user_id,
                requested_tenant_id,
                actor=actor,
            )
        except TenantMembershipNotFoundError as exc:
            raise _TenantMemberOperationFailure(
                404, 1003, "membership not found"
            ) from exc
        except LastActiveOwnerError as exc:
            raise _TenantMemberOperationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                500, 1007, "failed to remove member", str(exc)
            ) from exc

        return {"success": True}

    @router.post("/tenants/{tenant_id}/leave")
    async def leave_tenant(
        tenant_id: str,
        principal: TenantMemberPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        if not isinstance(principal, TenantMemberPrincipal):
            raise RuntimeError("principal dependency must return TenantMemberPrincipal")
        if principal.tenant_id <= 0:
            raise _TenantMemberOperationFailure(401, 1001, "workspace context missing")
        requested_tenant_id = _tenant_id_for_add(tenant_id)
        if (
            requested_tenant_id != principal.tenant_id
            and not principal.cross_tenant_superuser
        ):
            raise _TenantMemberOperationFailure(
                403,
                1002,
                "Access denied: URL workspace does not match the active workspace",
            )
        if not principal.can_view_members:
            raise _TenantMemberOperationFailure(
                403, 1002, "workspace viewer access required"
            )
        caller_id = principal.user_id
        if not caller_id:
            raise _TenantMemberOperationFailure(
                401, 1001, "caller user id missing from context"
            )

        actor = TenantMembershipActor(
            user_id=caller_id,
            role=principal.actor_role,
            api_key_scoped=principal.api_key_scoped,
        )
        try:
            member_service.remove_member(
                caller_id,
                requested_tenant_id,
                actor=actor,
            )
        except TenantMembershipNotFoundError as exc:
            raise _TenantMemberOperationFailure(
                404, 1003, "you are not a member of this workspace"
            ) from exc
        except LastActiveOwnerError as exc:
            raise _TenantMemberOperationFailure(409, 1005, str(exc)) from exc
        except Exception as exc:
            raise _TenantMemberOperationFailure(
                500, 1007, "failed to leave workspace", str(exc)
            ) from exc

        return {"success": True}

    return router


__all__ = [
    "TenantMemberPrincipal",
    "TenantMemberAccount",
    "TenantMemberUser",
    "TenantMemberUserNotFoundError",
    "TenantMemberUserLookup",
    "create_tenant_member_router",
]
