"""HTTP routes for enqueueing and managing mid-turn agent messages."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from rag_agentic.application.agent_steer_service import (
    AgentSteerService,
    SteerRequestError,
)


def create_agent_steer_router(
    service: AgentSteerService, *, principal_dependency
) -> APIRouter:
    router = APIRouter()

    @router.post("/sessions/{session_id}/steer")
    async def submit_steer(
        session_id: str,
        request: Request,
        principal: Any = Depends(principal_dependency),
    ):
        try:
            body = await request.json()
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=400, detail="invalid JSON request body"
            ) from exc
        if not isinstance(body, dict):
            raise HTTPException(
                status_code=400, detail="request body must be a JSON object"
            )
        return await _invoke(service.submit, principal, session_id, body)

    @router.get("/sessions/{session_id}/steer")
    async def list_steer(
        session_id: str,
        principal: Any = Depends(principal_dependency),
    ):
        return await _invoke(service.list_pending, principal, session_id)

    @router.post("/sessions/{session_id}/steer/{steer_id}/inject")
    async def promote_steer(
        session_id: str,
        steer_id: str,
        principal: Any = Depends(principal_dependency),
    ):
        return await _invoke(service.promote, principal, session_id, steer_id)

    @router.delete("/sessions/{session_id}/steer/{steer_id}")
    async def delete_steer(
        session_id: str,
        steer_id: str,
        principal: Any = Depends(principal_dependency),
    ):
        return await _invoke(service.delete, principal, session_id, steer_id)

    return router


async def _invoke(method, *args):
    try:
        return await asyncio.to_thread(method, *args)
    except SteerRequestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


__all__ = ["create_agent_steer_router"]
