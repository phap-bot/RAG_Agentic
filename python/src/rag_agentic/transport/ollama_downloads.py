"""FastAPI adapter for Go-compatible Ollama initialization endpoints."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.ollama_download_service import (
    DownloadTaskNotFoundError,
    OllamaDownloadService,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OllamaDownloadPrincipal:
    """Trusted access level supplied by the host authentication middleware."""

    is_admin: bool


class _OllamaRoute(APIRoute):
    def get_route_handler(self):
        original = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original(request)
            except HTTPException as exc:
                code = {400: 1000, 403: 1002, 404: 1003}.get(exc.status_code, 1007)
                message = exc.detail if isinstance(exc.detail, str) else "Request failed"
                return JSONResponse(status_code=exc.status_code, content={"success": False, "error": {"code": code, "message": message, "details": None}})
            except DownloadTaskNotFoundError:
                return JSONResponse(status_code=404, content={"success": False, "error": {"code": 1003, "message": "下载任务不存在", "details": None}})
            except Exception:
                logger.exception("Ollama initialization request failed path=%s", request.url.path)
                return JSONResponse(status_code=500, content={"success": False, "error": {"code": 1007, "message": "Internal server error", "details": None}})

        return handle


def create_ollama_download_router(
    service: OllamaDownloadService,
    *,
    principal_dependency: Callable[..., OllamaDownloadPrincipal],
) -> APIRouter:
    """Mount under ``/initialization`` with host supplied Viewer/Admin auth."""
    router = APIRouter(route_class=_OllamaRoute)

    def require_principal(principal: OllamaDownloadPrincipal) -> None:
        if not isinstance(principal, OllamaDownloadPrincipal):
            raise RuntimeError("principal dependency must return OllamaDownloadPrincipal")

    def require_admin(principal: OllamaDownloadPrincipal) -> None:
        require_principal(principal)
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="admin access required")

    @router.get("/ollama/status")
    async def status(principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_principal(principal)
        return service.check_status()

    @router.post("/ollama/models/check")
    async def check_models(request: Request, principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_admin(principal)
        try:
            body = await request.json()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from None
        models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(models, list) or any(not isinstance(model, str) for model in models):
            raise HTTPException(status_code=400, detail="models must be an array of strings")
        return service.check_models(models)

    @router.post("/ollama/models/download")
    async def download_model(request: Request, principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_admin(principal)
        try:
            body = await request.json()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="request body must be valid JSON") from None
        model_name = body.get("modelName") if isinstance(body, dict) else None
        if not isinstance(model_name, str) or not model_name:
            raise HTTPException(status_code=400, detail="modelName is required")
        return service.start_download(model_name)

    @router.get("/ollama/download/progress/{task_id}")
    async def download_progress(task_id: str, principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_principal(principal)
        if not task_id:
            raise HTTPException(status_code=400, detail="任务ID不能为空")
        return service.get_progress(task_id)

    @router.get("/ollama/download/tasks")
    async def download_tasks(principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_principal(principal)
        return service.list_tasks()

    @router.get("/ollama/models")
    async def list_models(principal: OllamaDownloadPrincipal = Depends(principal_dependency)) -> dict[str, Any]:
        require_principal(principal)
        return service.list_models()

    return router


__all__ = ["OllamaDownloadPrincipal", "create_ollama_download_router"]
