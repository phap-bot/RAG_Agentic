"""FastAPI transport for caller-scoped long-term memory operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.memory_extraction_runtime import (
    MemoryConsolidationDisabledError,
    MemoryExtractionRuntime,
)
from rag_agentic.application.memory_item_management import (
    MemoryItemDisabledError,
    MemoryItemSensitiveContentError,
    MemoryTopicNotFoundError,
)
from rag_agentic.application.repository.memory import MemoryConflictError
from rag_agentic.models.memory import (
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_PENDING,
    MEMORY_STATUS_SUPERSEDED,
    MemoryItem,
    MemoryScope,
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MemoryAPIPrincipal:
    """Trusted host identity; subject_id must be the principal's storage ID."""

    tenant_id: int
    subject_id: str


class _MemoryRoute(APIRoute):
    """Return the same success/error envelope as Go's API middleware."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as error:
                detail = error.detail
                if isinstance(detail, dict):
                    message = str(detail.get("message", "Request failed"))
                    details = detail.get("details")
                    code = detail.get("code", _error_code(error.status_code))
                else:
                    message = detail if isinstance(detail, str) else "Request failed"
                    details = None
                    code = _error_code(error.status_code)
                content: dict[str, object] = {
                    "success": False,
                    "error": {
                        "code": code,
                        "message": message,
                    },
                }
                if details is not None:
                    content["error"]["details"] = details
                return JSONResponse(content, status_code=error.status_code)
            except Exception:
                _logger.exception("memory request failed path=%s", request.url.path)
                return JSONResponse(
                    {
                        "success": False,
                        "error": {"code": 1007, "message": "Internal server error"},
                    },
                    status_code=500,
                )

        return handle


def create_memory_router(
    runtime: MemoryExtractionRuntime,
    *,
    principal_dependency: Callable[..., MemoryAPIPrincipal],
) -> APIRouter:
    """Mount the user-owned consolidation endpoint under ``/memory``."""
    router = APIRouter(route_class=_MemoryRoute)

    @router.get("/memory/items")
    def list_items(
        status: str = Query(default=""),
        limit: str = Query(default="50"),
        offset: str = Query(default="0"),
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        if status not in {
            "",
            MEMORY_STATUS_ACTIVE,
            MEMORY_STATUS_SUPERSEDED,
            MEMORY_STATUS_ARCHIVED,
            MEMORY_STATUS_PENDING,
        }:
            raise HTTPException(status_code=400, detail="unsupported status")
        page_limit = _parse_int(limit, 50)
        if page_limit <= 0 or page_limit > 200:
            page_limit = 50
        page_offset = max(0, _parse_int(offset, 0))
        try:
            items, total = runtime.repository.list_items(
                scope, status=status, limit=page_limit, offset=page_offset
            )
        except Exception as error:
            _logger.exception("memory list failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to list memories", error) from None
        return {
            "success": True,
            "data": [_memory_item_json(item) for item in items],
            "total": total,
        }

    @router.get("/memory/settings")
    def get_settings(
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            return {"success": True, "data": asdict(runtime.get_settings(scope))}
        except Exception as error:
            _logger.exception("memory settings read failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to load memory settings", error) from None

    @router.put("/memory/settings")
    async def update_settings(
        request: Request,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        enabled = await _read_enabled_request(request)
        if enabled is None:
            raise HTTPException(status_code=400, detail="enabled is required")
        try:
            return {"success": True, "data": asdict(runtime.set_enabled(scope, enabled))}
        except Exception as error:
            _logger.exception("memory settings update failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to update memory settings", error) from None

    @router.post("/memory/items")
    async def create_item(
        request: Request,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        kind, content, importance = await _read_item_request(request, include_kind=True)
        try:
            item = runtime.create_item(scope, kind, content, importance)
        except (MemoryItemDisabledError, MemoryItemSensitiveContentError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory create failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to create memory", error) from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.put("/memory/items/{item_id}")
    async def update_item(
        item_id: str,
        request: Request,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        _, content, importance = await _read_item_request(request, include_kind=False)
        try:
            item = runtime.update_item(scope, item_id, content, importance)
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except MemoryItemSensitiveContentError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory update failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to update memory", error) from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.delete("/memory/items/{item_id}")
    def delete_item(
        item_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            runtime.delete_item(scope, item_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory delete failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to delete memory", error) from None
        return {"success": True}

    @router.delete("/memory/items")
    def clear_items(
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            removed = runtime.clear_memories(scope)
        except Exception as error:
            _logger.exception("memory clear failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to clear memories", error) from None
        return {"success": True, "removed": removed}

    @router.get("/memory/topics")
    def list_topics(
        limit: str = Query(default="50"),
        offset: str = Query(default="0"),
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        page_limit = _parse_int(limit, 50)
        if page_limit <= 0 or page_limit > 200:
            page_limit = 50
        page_offset = max(0, _parse_int(offset, 0))
        try:
            topics, total = runtime.list_topics(
                scope, limit=page_limit, offset=page_offset
            )
        except Exception as error:
            _logger.exception("memory topic list failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to list topics", error) from None
        return {
            "success": True,
            "data": [asdict(topic) for topic in topics],
            "total": total,
        }

    @router.post("/memory/topics/{topic_id}/promote")
    def promote_topic(
        topic_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            item = runtime.promote_topic(scope, topic_id)
        except MemoryTopicNotFoundError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except (MemoryItemDisabledError, MemoryItemSensitiveContentError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory topic promotion failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to promote topic", error) from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.delete("/memory/topics/{topic_id}")
    def delete_topic(
        topic_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            runtime.delete_topic(scope, topic_id)
        except MemoryTopicNotFoundError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except Exception as error:
            _logger.exception("memory topic delete failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to delete topic", error) from None
        return {"success": True}

    @router.get("/memory/documents")
    def list_documents(
        limit: str = Query(default="50"),
        offset: str = Query(default="0"),
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        page_limit = _parse_int(limit, 50)
        if page_limit <= 0 or page_limit > 200:
            page_limit = 50
        page_offset = max(0, _parse_int(offset, 0))
        try:
            documents, total = runtime.list_documents(
                scope, limit=page_limit, offset=page_offset
            )
        except Exception as error:
            _logger.exception("memory document list failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to list documents", error) from None
        return {"success": True, "data": [asdict(document) for document in documents], "total": total}

    @router.delete("/memory/documents/{affinity_id}")
    def delete_document(
        affinity_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            runtime.delete_document(scope, affinity_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except Exception as error:
            _logger.exception("memory document delete failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to delete document affinity", error) from None
        return {"success": True}

    @router.post("/memory/items/{item_id}/confirm")
    def confirm_item(
        item_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            item = runtime.confirm_item(scope, item_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory confirmation failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to confirm memory", error) from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.post("/memory/items/{item_id}/reject")
    def reject_item(
        item_id: str,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            runtime.reject_item(scope, item_id)
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception as error:
            _logger.exception("memory rejection failed tenant_id=%s", scope.tenant_id)
            raise _internal_error("Failed to reject memory", error) from None
        return {"success": True}

    @router.post("/memory/consolidate")
    def consolidate(
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            result = runtime.consolidate_now(scope)
        except MemoryConsolidationDisabledError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except Exception as error:
            _logger.exception(
                "manual memory consolidation failed tenant_id=%s",
                scope.tenant_id,
            )
            raise _internal_error("Failed to consolidate memories", error) from None
        data = asdict(result)
        if not result.skipped:
            data.pop("skipped")
        return {"success": True, "data": data}

    return router


def _principal_scope(principal: object) -> MemoryScope:
    if not isinstance(principal, MemoryAPIPrincipal):
        raise HTTPException(status_code=401, detail="no principal in request")
    if principal.tenant_id <= 0 or not principal.subject_id.strip():
        raise HTTPException(status_code=401, detail="memory principal is required")
    return MemoryScope(principal.tenant_id, principal.subject_id)


def _error_code(status_code: int) -> int:
    return {
        400: 1000,
        401: 1001,
        403: 1002,
        404: 1003,
        409: 1005,
    }.get(status_code, 1007)


def _internal_error(message: str, error: Exception | None = None) -> HTTPException:
    detail: dict[str, object] = {"message": message}
    if error is not None:
        detail["details"] = str(error)
    return HTTPException(status_code=500, detail=detail)


def _parse_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


async def _read_item_request(
    request: Request, *, include_kind: bool
) -> tuple[str, str, int]:
    try:
        value = await request.json()
    except Exception as error:
        raise _validation_error(error) from None
    if not isinstance(value, dict):
        raise _validation_error()
    kind = value.get("kind", "")
    content = value.get("content", "")
    importance = value.get("importance", 0)
    if (
        not isinstance(kind, str)
        or not isinstance(content, str)
        or type(importance) is not int
    ):
        raise _validation_error()
    return (kind if include_kind else ""), content, importance


async def _read_enabled_request(request: Request) -> bool | None:
    try:
        value = await request.json()
    except Exception as error:
        raise _validation_error(error) from None
    if not isinstance(value, dict):
        raise _validation_error()
    if "enabled" not in value or value["enabled"] is None:
        return None
    enabled = value["enabled"]
    if not isinstance(enabled, bool):
        raise _validation_error()
    return enabled


def _validation_error(error: Exception | None = None) -> HTTPException:
    detail: dict[str, object] = {"code": 1010, "message": "Invalid request data"}
    if error is not None:
        detail["details"] = str(error)
    return HTTPException(status_code=400, detail=detail)


def _memory_item_json(item: MemoryItem) -> dict[str, object]:
    """Match the Go MemoryItem JSON names and optional replacement field."""
    value: dict[str, object] = {
        "id": item.id,
        "tenant_id": item.tenant_id,
        "subject_id": item.subject_id,
        "kind": item.kind,
        "content": item.content,
        "topic": item.topic,
        "normalized_key": item.normalized_key,
        "importance": item.importance,
        "origin": item.origin,
        "status": item.status,
        "source_session_id": item.source_session_id,
        "source_message_id": item.source_message_id,
        "valid_from": item.valid_from,
        "invalid_at": item.invalid_at,
        "expires_at": item.expires_at,
        "superseded_by": item.superseded_by,
        "last_used_at": item.last_used_at,
        "use_count": item.use_count,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
    }
    if item.replaces_id:
        value["replaces_id"] = item.replaces_id
    return value


__all__ = ["MemoryAPIPrincipal", "create_memory_router"]
