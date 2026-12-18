"""FastAPI transport adapters for system parser-engine catalog routes."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.parser_engine_catalog_service import (
    ParserEngineCatalogService,
)
from rag_agentic.models.parser_engine import parser_engine_config_from_mapping

logger = logging.getLogger(__name__)


class _ParserEngineRoute(APIRoute):
    """Keep Go's code/message HTTP error envelope for this API surface."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                message = exc.detail if isinstance(exc.detail, str) else "Request failed"
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"code": 1, "msg": message},
                )
            except Exception:
                logger.exception("parser engine route failed path=%s", request.url.path)
                return JSONResponse(
                    status_code=500,
                    content={"code": 1, "msg": "Internal server error"},
                )

        return handle


@dataclass(frozen=True, slots=True)
class ParserEnginePrincipal:
    """Trusted tenant identity supplied by the host auth middleware."""

    tenant_id: int
    is_admin: bool


def create_parser_engine_router(
    service: ParserEngineCatalogService,
    *,
    principal_dependency: Callable[..., ParserEnginePrincipal],
) -> APIRouter:
    """Create GET/POST parser engine routes under a host-selected prefix."""
    router = APIRouter(route_class=_ParserEngineRoute)

    @router.get("/parser-engines")
    async def list_parser_engines(
        principal: ParserEnginePrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ParserEnginePrincipal):
            raise RuntimeError("principal dependency must return ParserEnginePrincipal")
        return service.list_parser_engines(principal.tenant_id)

    @router.post("/parser-engines/check")
    async def check_parser_engines(
        request: Request,
        principal: ParserEnginePrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ParserEnginePrincipal):
            raise RuntimeError("principal dependency must return ParserEnginePrincipal")
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="admin access required")
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("request body must be an object")
            config = parser_engine_config_from_mapping(body)
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail="请求体格式错误") from None
        return service.check_parser_engines(principal.tenant_id, config)

    return router


__all__ = ["ParserEnginePrincipal", "create_parser_engine_router"]
