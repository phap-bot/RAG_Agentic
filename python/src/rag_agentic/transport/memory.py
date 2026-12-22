"""FastAPI transport for caller-scoped long-term memory operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Callable

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from rag_agentic.application.memory_extraction_runtime import (
    MemoryConsolidationDisabledError,
    MemoryExtractionRuntime,
)
from rag_agentic.application.memory_item_management import (
    MemoryItemDisabledError,
    MemoryItemSensitiveContentError,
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


class _CreateMemoryItemRequest(BaseModel):
    kind: str = ""
    content: str
    importance: int = 0


class _UpdateMemoryItemRequest(BaseModel):
    content: str
    importance: int = 0


def create_memory_router(
    runtime: MemoryExtractionRuntime,
    *,
    principal_dependency: Callable[..., MemoryAPIPrincipal],
) -> APIRouter:
    """Mount the user-owned consolidation endpoint under ``/memory``."""
    router = APIRouter()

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
        except Exception:
            _logger.exception("memory list failed tenant_id=%s", scope.tenant_id)
            raise HTTPException(status_code=500, detail="failed to list memories") from None
        return {
            "success": True,
            "data": [_memory_item_json(item) for item in items],
            "total": total,
        }

    @router.post("/memory/items")
    def create_item(
        request: _CreateMemoryItemRequest,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            item = runtime.create_item(
                scope, request.kind, request.content, request.importance
            )
        except (MemoryItemDisabledError, MemoryItemSensitiveContentError) as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception:
            _logger.exception("memory create failed tenant_id=%s", scope.tenant_id)
            raise HTTPException(status_code=500, detail="failed to create memory") from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.put("/memory/items/{item_id}")
    def update_item(
        item_id: str,
        request: _UpdateMemoryItemRequest,
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            item = runtime.update_item(
                scope, item_id, request.content, request.importance
            )
        except LookupError:
            raise HTTPException(status_code=404, detail="memory not found") from None
        except MemoryItemSensitiveContentError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except MemoryConflictError as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        except Exception:
            _logger.exception("memory update failed tenant_id=%s", scope.tenant_id)
            raise HTTPException(status_code=500, detail="failed to update memory") from None
        return {"success": True, "data": _memory_item_json(item)}

    @router.post("/memory/consolidate")
    def consolidate(
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        scope = _principal_scope(principal)
        try:
            result = runtime.consolidate_now(scope)
        except MemoryConsolidationDisabledError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except Exception:
            _logger.exception(
                "manual memory consolidation failed tenant_id=%s",
                scope.tenant_id,
            )
            raise HTTPException(status_code=500, detail="failed to consolidate memories") from None
        data = asdict(result)
        if not result.skipped:
            data.pop("skipped")
        return {"success": True, "data": data}

    return router


def _principal_scope(principal: object) -> MemoryScope:
    if not isinstance(principal, MemoryAPIPrincipal):
        raise RuntimeError("principal dependency must return MemoryAPIPrincipal")
    if principal.tenant_id <= 0 or not principal.subject_id.strip():
        raise HTTPException(status_code=401, detail="memory principal is required")
    return MemoryScope(principal.tenant_id, principal.subject_id)


def _parse_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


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
