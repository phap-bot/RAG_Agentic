"""FastAPI transport adapter for the Go-compatible model-debug workflow.

Authentication is supplied by the embedding application. This module only
accepts a trusted principal dependency; tenant and role values never come from
the multipart request.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse
from starlette.formparsers import MultiPartException
from starlette.requests import Request as StarletteRequest

from rag_agentic.application.model_debug_service import (
    execute_model_debug,
    parse_model_debug_request,
)
from rag_agentic.application.model_service import ModelNotFoundError, ModelService
from rag_agentic.application.temporary_document_parse import max_file_size_bytes
from rag_agentic.models.runtime import ModelRuntime

logger = logging.getLogger(__name__)


class _ModelDebugRoute(APIRoute):
    """Translate framework and service failures to Go's API error envelope."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                code = {400: 1000, 401: 1001, 403: 1002, 404: 1003}.get(
                    exc.status_code, 1007
                )
                message = exc.detail if isinstance(exc.detail, str) else "Request failed"
                return _error_response(exc.status_code, code, message)
            except ModelNotFoundError:
                return _error_response(404, 1003, "Model not found")
            except Exception:
                logger.exception("model debug request failed path=%s", request.url.path)
                return _error_response(500, 1007, "Internal server error")

        return handle


def _error_response(status_code: int, code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "error": {"code": code, "message": message, "details": None},
        },
    )


@dataclass(frozen=True, slots=True)
class ModelDebugPrincipal:
    """Trusted identity resolved by the host application's auth middleware."""

    tenant_id: int
    is_admin: bool
    system_admin: bool = False


class _BodyTooLarge(Exception):
    """Raised while Starlette is consuming an oversized multipart body."""


class _LimitedRequest(StarletteRequest):
    def __init__(self, scope, receive, max_bytes: int):
        super().__init__(scope, receive)
        self._max_bytes = max_bytes

    async def stream(self):
        total = 0
        async for chunk in super().stream():
            total += len(chunk)
            if total > self._max_bytes:
                raise _BodyTooLarge
            yield chunk


def create_model_debug_router(
    service: ModelService,
    *,
    principal_dependency: Callable[..., ModelDebugPrincipal],
    runtime: ModelRuntime | None = None,
    max_file_bytes: int | None = None,
) -> APIRouter:
    """Create ``POST /{model_id}/debug`` under a caller-selected prefix.

    The host application owns authentication and must provide a dependency
    returning :class:`ModelDebugPrincipal`. The adapter enforces Admin+ before
    it reads the upload or invokes a provider.
    """
    router = APIRouter(route_class=_ModelDebugRoute)
    upload_limit = max_file_size_bytes() if max_file_bytes is None else max_file_bytes
    # Go's MaxBytesReader gives multipart framing a fixed envelope allowance.
    body_limit = upload_limit + 1 * 1024 * 1024

    @router.post("/{model_id}/debug")
    async def debug_model(
        model_id: str,
        request: Request,
        principal: ModelDebugPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelDebugPrincipal):
            raise RuntimeError("principal dependency must return ModelDebugPrincipal")
        if not principal.is_admin:
            raise HTTPException(status_code=403, detail="admin access required")
        if not model_id.strip():
            raise HTTPException(status_code=400, detail="Model ID cannot be empty")
        content_type = request.headers.get("content-type", "")
        normalized_content_type = content_type.lower()
        if not (
            normalized_content_type.startswith("multipart/form-data")
            or normalized_content_type.startswith("application/x-www-form-urlencoded")
        ):
            raise HTTPException(status_code=400, detail="form data is required")
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > body_limit:
                    raise HTTPException(
                        status_code=400,
                        detail=f"file cannot exceed {upload_limit // (1024 * 1024)} MB",
                    )
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid Content-Length") from None

        limited = _LimitedRequest(request.scope, request.receive, body_limit)
        try:
            form = await limited.form(max_files=1, max_fields=10)
        except _BodyTooLarge:
            raise HTTPException(
                status_code=400,
                detail=f"file cannot exceed {upload_limit // (1024 * 1024)} MB",
            ) from None
        except (MultiPartException, ValueError):
            raise HTTPException(status_code=400, detail="invalid multipart request") from None

        try:
            def field(name: str) -> str:
                values = form.getlist(name)
                value = values[0] if values else ""
                return value if isinstance(value, str) else ""

            uploaded = form.get("file")
            file_bytes = b""
            file_name = ""
            if uploaded is not None:
                if not hasattr(uploaded, "read"):
                    raise HTTPException(status_code=400, detail="invalid file upload")
                file_name = uploaded.filename or ""
                file_bytes = await uploaded.read(upload_limit + 1)
                if len(file_bytes) > upload_limit:
                    raise HTTPException(
                        status_code=400,
                        detail=f"file cannot exceed {upload_limit // (1024 * 1024)} MB",
                    )
            try:
                debug_input = parse_model_debug_request(
                    tenant_id=principal.tenant_id,
                    model_id=model_id,
                    input_text=field("input"),
                    options_json=field("options"),
                    documents_json=field("documents"),
                    file_bytes=file_bytes,
                    file_name=file_name,
                    system_admin=principal.system_admin,
                    max_file_bytes=upload_limit,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from None
        finally:
            await form.close()
        return execute_model_debug(service, debug_input, runtime=runtime)

    return router


__all__ = ["ModelDebugPrincipal", "create_model_debug_router"]
