"""HTTP transport for tenant sandbox configuration CRUD."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.repository.tenant_sandbox_config import (
    SandboxConfigCordonedError,
)
from rag_agentic.application.tenant_sandbox_config_service import (
    CreateSandboxConfigInput,
    DockerSandboxDisabledError,
    NamedSandboxBackendUnsupportedError,
    SandboxConfigBadRequestError,
    SandboxConfigNameRequiredError,
    SandboxConfigNotFoundError,
    SandboxInventory,
    SandboxInventoryUnverifiableError,
    SandboxSnapshotReleaseFailedError,
    SandboxesStillLiveError,
    TenantSandboxConfigService,
    UpdateSandboxConfigInput,
)
from rag_agentic.sandbox.config_merge import sandbox_config_for_response
from rag_agentic.sandbox.config_validation import SandboxConfigValidationError
from rag_agentic.sandbox.outbound_url_policy import UnsafeOutboundURLError
from rag_agentic.sandbox.tenant_config import TenantSandboxConfig


logger = logging.getLogger(__name__)
class _SandboxConfigRoute(APIRoute):
    """Keep the sandbox API's stable success/error envelope."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                return _error_response(
                    exc.status_code,
                    {400: 1000, 401: 1001, 403: 1002, 404: 1004}.get(
                        exc.status_code, 1007
                    ),
                    exc.detail if isinstance(exc.detail, str) else "Request failed",
                )
            except SandboxConfigNotFoundError as exc:
                return _error_response(404, 1004, str(exc))
            except SandboxConfigBadRequestError as exc:
                return _error_response(400, 1000, str(exc))
            except SandboxesStillLiveError as exc:
                return JSONResponse(
                    status_code=409,
                    content={
                        "success": False,
                        "error": {
                            "code": "sandboxes_still_live",
                            "message": "sandbox config still owns live sandboxes",
                            "data": _inventory_response(exc.inventory),
                        },
                    },
                )
            except (SandboxInventoryUnverifiableError, SandboxSnapshotReleaseFailedError) as exc:
                return _error_response(409, 1009, str(exc))
            except SandboxConfigCordonedError:
                return _error_response(
                    423, 1009, "sandbox config is being modified by another request"
                )
            except Exception:
                logger.exception("sandbox config request failed path=%s", request.url.path)
                return _error_response(500, 1007, "Internal server error")

        return handle


@dataclass(frozen=True, slots=True)
class SandboxConfigPrincipal:
    """Trusted authorization result supplied by the host authentication layer."""

    tenant_id: int
    can_view: bool
    can_manage: bool
    api_key_scoped: bool = False
    api_key_full_access: bool = False


def _error_response(status_code: int, code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "error": {"code": code, "message": message}},
    )


def _require_access(principal: SandboxConfigPrincipal, *, manage: bool) -> None:
    if principal.api_key_scoped and not principal.api_key_full_access:
        raise HTTPException(status_code=403, detail="sandbox config requires a full-access API key")
    if manage and not principal.can_manage:
        raise HTTPException(status_code=403, detail="sandbox config administrator required")
    if not manage and not principal.can_view:
        raise HTTPException(status_code=403, detail="sandbox config viewer access required")


def _config_from_body(body: dict[str, Any]) -> TenantSandboxConfig | None:
    raw = body.get("config")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="config must be an object")
    try:
        return TenantSandboxConfig.from_json_dict(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _request_fields(body: dict[str, Any]) -> tuple[str, str, TenantSandboxConfig | None]:
    name = body.get("name", "")
    description = body.get("description", "")
    if not isinstance(name, str) or not isinstance(description, str):
        raise HTTPException(status_code=400, detail="name and description must be strings")
    return name, description, _config_from_body(body)


def _response(entity: Any) -> dict[str, Any]:
    config = (
        TenantSandboxConfig.from_json_dict(entity.config)
        if entity.config is not None
        else None
    )
    safe_config = sandbox_config_for_response(config, mask_secrets=True)
    result: dict[str, Any] = {
        "id": entity.id,
        "name": entity.name,
        "sandbox_type": entity.sandbox_type,
        "config": safe_config.to_json_dict() if safe_config is not None else None,
        "created_at": entity.created_at,
        "updated_at": entity.updated_at,
    }
    if entity.description:
        result["description"] = entity.description
    return result


def _inventory_response(inventory: SandboxInventory) -> dict[str, Any]:
    result: dict[str, Any] = {"sandbox_count": inventory.sandbox_count}
    if inventory.session_ids:
        result["session_ids"] = list(inventory.session_ids)
    if inventory.agent_names:
        result["agent_names"] = list(inventory.agent_names)
    if inventory.user_sandbox_count:
        result["user_sandbox_count"] = inventory.user_sandbox_count
    if inventory.unverifiable:
        result["unverifiable"] = True
    return result


def _raise_if_config_invalid(exc: Exception) -> None:
    if isinstance(
        exc,
        (
            SandboxConfigBadRequestError,
            SandboxConfigNameRequiredError,
            NamedSandboxBackendUnsupportedError,
            DockerSandboxDisabledError,
            SandboxConfigValidationError,
            UnsafeOutboundURLError,
        ),
    ):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise exc


def create_sandbox_config_router(
    service: TenantSandboxConfigService,
    *,
    principal_dependency: Callable[..., SandboxConfigPrincipal],
) -> APIRouter:
    """Build named config CRUD routes under a host-selected API prefix."""
    router = APIRouter(route_class=_SandboxConfigRoute)

    @router.get("/sandbox-configs")
    async def list_configs(
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=False)
        try:
            rows = [_response(row) for row in service.list(principal.tenant_id)]
            disabled = service.workspace_scripts_disabled(principal.tenant_id)
        except Exception as exc:
            _raise_if_config_invalid(exc)
        return {
            "success": True,
            "data": rows,
            "workspace_scripts_disabled": disabled,
        }

    @router.post("/sandbox-configs", status_code=201)
    async def create_config(
        body: dict[str, Any] = Body(...),
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=True)
        name, description, config = _request_fields(body)
        try:
            entity = service.create(
                principal.tenant_id,
                CreateSandboxConfigInput(name, description, config),
            )
        except Exception as exc:
            _raise_if_config_invalid(exc)
        return {"success": True, "data": _response(entity)}

    @router.get("/sandbox-configs/{config_id}")
    async def get_config(
        config_id: str,
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=False)
        entity = service.get(principal.tenant_id, config_id)
        if entity is None:
            raise HTTPException(status_code=404, detail="sandbox config not found")
        return {"success": True, "data": _response(entity)}

    @router.put("/sandbox-configs/workspace-policy")
    async def set_workspace_policy(
        body: dict[str, Any] = Body(...),
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=True)
        disabled = body.get("scripts_disabled")
        if not isinstance(disabled, bool):
            raise HTTPException(status_code=400, detail="scripts_disabled must be a boolean")
        service.set_workspace_scripts_disabled(principal.tenant_id, disabled)
        return {"success": True, "workspace_scripts_disabled": disabled}

    @router.get("/sandbox-configs/{config_id}/sandboxes")
    async def config_inventory(
        config_id: str,
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=True)
        inventory = service.inventory(principal.tenant_id, config_id)
        return {"success": True, "data": _inventory_response(inventory)}

    @router.delete("/sandbox-configs/{config_id}")
    async def delete_config(
        config_id: str,
        force: str = Query(default="false"),
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=True)
        service.delete(principal.tenant_id, config_id, force=force == "true")
        return {"success": True}

    @router.put("/sandbox-configs/{config_id}")
    async def update_config(
        config_id: str,
        body: dict[str, Any] = Body(...),
        principal: SandboxConfigPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, SandboxConfigPrincipal):
            raise RuntimeError("principal dependency must return SandboxConfigPrincipal")
        _require_access(principal, manage=True)
        name, description, config = _request_fields(body)
        try:
            entity = service.update(
                principal.tenant_id,
                config_id,
                UpdateSandboxConfigInput(name, description, config),
            )
        except Exception as exc:
            _raise_if_config_invalid(exc)
        if entity is None:
            raise HTTPException(status_code=404, detail="sandbox config not found")
        return {"success": True, "data": _response(entity)}

    return router


__all__ = [
    "SandboxConfigPrincipal",
    "create_sandbox_config_router",
]
