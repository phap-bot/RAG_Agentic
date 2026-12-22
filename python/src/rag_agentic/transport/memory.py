"""FastAPI transport for caller-scoped long-term memory operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Callable

from fastapi import APIRouter, Depends, HTTPException

from rag_agentic.application.memory_extraction_runtime import (
    MemoryConsolidationDisabledError,
    MemoryExtractionRuntime,
)
from rag_agentic.models.memory import MemoryScope

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MemoryAPIPrincipal:
    """Trusted host identity; subject_id must be the principal's storage ID."""

    tenant_id: int
    subject_id: str


def create_memory_router(
    runtime: MemoryExtractionRuntime,
    *,
    principal_dependency: Callable[..., MemoryAPIPrincipal],
) -> APIRouter:
    """Mount the user-owned consolidation endpoint under ``/memory``."""
    router = APIRouter()

    @router.post("/memory/consolidate")
    def consolidate(
        principal: MemoryAPIPrincipal = Depends(principal_dependency),
    ) -> dict[str, object]:
        if not isinstance(principal, MemoryAPIPrincipal):
            raise RuntimeError("principal dependency must return MemoryAPIPrincipal")
        if principal.tenant_id <= 0 or not principal.subject_id.strip():
            raise HTTPException(status_code=401, detail="memory principal is required")
        try:
            result = runtime.consolidate_now(
                MemoryScope(principal.tenant_id, principal.subject_id)
            )
        except MemoryConsolidationDisabledError as error:
            raise HTTPException(status_code=400, detail=str(error)) from None
        except Exception:
            _logger.exception(
                "manual memory consolidation failed tenant_id=%s",
                principal.tenant_id,
            )
            raise HTTPException(status_code=500, detail="failed to consolidate memories") from None
        data = asdict(result)
        if not result.skipped:
            data.pop("skipped")
        return {"success": True, "data": data}

    return router


__all__ = ["MemoryAPIPrincipal", "create_memory_router"]
