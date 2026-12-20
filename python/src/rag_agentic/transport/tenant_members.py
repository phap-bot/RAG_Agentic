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
            except Exception:
                logger.exception(
                    "tenant member request failed path=%s", request.url.path
                )
                return _error_response(500, 1007, "failed to list members")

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
    """Trusted host authorization result for tenant roster reads.

    The host resolves active membership and Viewer+ access, including API-key
    capability/full-access rules. The adapter checks path-tenant matching and
    permits a mismatch only for a trusted cross-tenant superuser.
    """

    tenant_id: int
    can_view_members: bool
    cross_tenant_superuser: bool = False
    api_key_scoped: bool = False


@dataclass(frozen=True, slots=True)
class TenantMemberUser:
    email: str
    username: str
    avatar: str = ""


class TenantMemberService(Protocol):
    def list_members_page(
        self, tenant_id: int, query: str, page: int, page_size: int
    ) -> tuple[list[TenantMembership], int]: ...


class TenantMemberUserLookup(Protocol):
    def get_users_by_ids(
        self, user_ids: list[str]
    ) -> Mapping[str, TenantMemberUser | None]: ...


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

    return router


__all__ = [
    "TenantMemberPrincipal",
    "TenantMemberUser",
    "TenantMemberUserLookup",
    "create_tenant_member_router",
]
