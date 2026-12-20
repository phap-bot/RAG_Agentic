"""FastAPI transport for platform system settings and safe summaries."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
from typing import Callable, FrozenSet

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.system_setting_summary import summarize_system_settings
from rag_agentic.application.system_settings_service import SystemSettingsService


logger = logging.getLogger(__name__)
SYSTEM_SETTINGS_READ_CAPABILITY = "system_settings_read"
SYSTEM_SETTINGS_MANAGE_CAPABILITY = "system_settings_manage"


class _SystemSettingsRoute(APIRoute):
    """Keep system-handler's raw ``{"error": ...}`` response contract."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                message = exc.detail if isinstance(exc.detail, str) else "Request failed"
                return JSONResponse(
                    status_code=exc.status_code, content={"error": message}
                )
            except Exception:
                logger.exception("system settings route failed path=%s", request.url.path)
                return JSONResponse(
                    status_code=500,
                    content={"error": "Internal server error"},
                )

        return handle


@dataclass(frozen=True, slots=True)
class SystemSettingsPrincipal:
    """Trusted user/API-key identity supplied by host authentication."""

    user_id: str = ""
    system_admin: bool = False
    api_key_scoped: bool = False
    api_key_capabilities: FrozenSet[str] = frozenset()


@dataclass(frozen=True, slots=True)
class SystemSettingsUserLabel:
    username: str = ""
    email: str = ""


def _require_read(principal: SystemSettingsPrincipal) -> None:
    if principal.api_key_scoped:
        if not principal.api_key_capabilities.intersection(
            {SYSTEM_SETTINGS_READ_CAPABILITY, SYSTEM_SETTINGS_MANAGE_CAPABILITY}
        ):
            raise HTTPException(status_code=403, detail="system settings read access required")
        return
    if not principal.system_admin:
        raise HTTPException(status_code=403, detail="system administrator required")


def _require_manage(principal: SystemSettingsPrincipal) -> None:
    if principal.api_key_scoped:
        if SYSTEM_SETTINGS_MANAGE_CAPABILITY not in principal.api_key_capabilities:
            raise HTTPException(status_code=403, detail="system settings manage access required")
        return
    if not principal.system_admin:
        raise HTTPException(status_code=403, detail="system administrator required")


def create_system_settings_router(
    service: SystemSettingsService,
    *,
    principal_dependency: Callable[..., SystemSettingsPrincipal],
    user_label_lookup: Callable[
        [set[str]], Mapping[str, SystemSettingsUserLabel | None]
    ]
    | None = None,
) -> APIRouter:
    """Create system admin settings routes under a host-selected prefix."""
    router = APIRouter(route_class=_SystemSettingsRoute)

    @router.get("/system/admin/settings-summary")
    async def settings_summary(
        principal: SystemSettingsPrincipal = Depends(principal_dependency),
        key: str = Query(default=""),
    ) -> list[dict[str, object]]:
        if not isinstance(principal, SystemSettingsPrincipal):
            raise RuntimeError("principal dependency must return SystemSettingsPrincipal")
        if principal.api_key_scoped or not principal.system_admin:
            raise HTTPException(status_code=403, detail="system administrator required")
        try:
            rows = service.list()
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="Failed to list system settings"
            ) from exc
        result = summarize_system_settings(rows, key.strip())
        if key.strip() and not result:
            raise HTTPException(status_code=404, detail="Unknown setting key")
        return result

    @router.get("/system/admin/settings")
    async def list_settings(
        principal: SystemSettingsPrincipal = Depends(principal_dependency),
    ) -> list[dict[str, object]]:
        if not isinstance(principal, SystemSettingsPrincipal):
            raise RuntimeError("principal dependency must return SystemSettingsPrincipal")
        _require_read(principal)
        try:
            return _enrich_modified_by(service.list(), user_label_lookup)
        except Exception as exc:
            raise HTTPException(
                status_code=500, detail="Failed to list system settings"
            ) from exc

    @router.get("/system/admin/settings/{key}")
    async def get_setting(
        key: str,
        principal: SystemSettingsPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        if not isinstance(principal, SystemSettingsPrincipal):
            raise RuntimeError("principal dependency must return SystemSettingsPrincipal")
        _require_read(principal)
        try:
            row = service.get(key)
            return _enrich_modified_by([row], user_label_lookup)[0]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.put("/system/admin/settings/{key}")
    async def update_setting(
        key: str,
        request: Request,
        principal: SystemSettingsPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        if not isinstance(principal, SystemSettingsPrincipal):
            raise RuntimeError("principal dependency must return SystemSettingsPrincipal")
        _require_manage(principal)
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid request: {exc}"
            ) from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid request: body must be an object")
        if body.get("value") is None:
            raise HTTPException(status_code=400, detail="value is required")
        try:
            row = service.update(key, body["value"], actor_id=principal.user_id)
            return _enrich_modified_by([row], user_label_lookup)[0]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/system/admin/settings/{key}")
    async def reset_setting(
        key: str,
        principal: SystemSettingsPrincipal = Depends(principal_dependency),
    ) -> dict[str, bool]:
        if not isinstance(principal, SystemSettingsPrincipal):
            raise RuntimeError("principal dependency must return SystemSettingsPrincipal")
        _require_manage(principal)
        try:
            service.reset(key, actor_id=principal.user_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"success": True}

    return router


def _enrich_modified_by(
    rows: list[dict[str, object]],
    lookup: Callable[[set[str]], Mapping[str, SystemSettingsUserLabel | None]]
    | None,
) -> list[dict[str, object]]:
    if lookup is None:
        return rows
    user_ids = {
        str(row.get("last_modified_by") or "").strip()
        for row in rows
        if str(row.get("last_modified_by") or "").strip()
    }
    if not user_ids:
        return rows
    try:
        users = lookup(user_ids)
    except Exception:
        logger.warning("system settings modified-by lookup failed", exc_info=True)
        return rows
    for row in rows:
        user = users.get(str(row.get("last_modified_by") or ""))
        if user is None:
            continue
        label = user.username.strip() or user.email.strip()
        if label:
            row["last_modified_by_name"] = label
    return rows


__all__ = [
    "SYSTEM_SETTINGS_MANAGE_CAPABILITY",
    "SYSTEM_SETTINGS_READ_CAPABILITY",
    "SystemSettingsPrincipal",
    "SystemSettingsUserLabel",
    "create_system_settings_router",
]
