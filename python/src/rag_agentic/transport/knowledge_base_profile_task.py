"""Queue and register generated knowledge-base profile tasks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, Protocol

from opentelemetry import context as otel_context

from rag_agentic.application.knowledge_base_profile import KnowledgeBaseProfileService
from rag_agentic.transport.sync_task import (
    SyncTaskExecutor,
    Task,
    TaskExecutionContext,
    TaskIDConflictError,
    TaskOptions,
)
from rag_agentic.tracing.langfuse import attach_traceparent

logger = logging.getLogger(__name__)

TYPE_KNOWLEDGE_BASE_PROFILE = "kb:profile"
QUEUE_SUMMARY = "summary"
PROFILE_DEBOUNCE_SECONDS = 30
PROFILE_TASK_TIMEOUT_SECONDS = 5 * 60
PROFILE_TASK_MAX_RETRIES = 2
_TRACING_KEYS = (
    "lf_trace_id",
    "lf_parent_obs_id",
    "lf_traceparent",
    "lf_user_id",
    "lf_session_id",
)


class ProfileTaskEnqueuer(Protocol):
    def enqueue(self, task: Task) -> Any: ...


@dataclass(frozen=True, slots=True)
class KnowledgeBaseProfileTaskDependencies:
    application: KnowledgeBaseProfileService


def knowledge_base_profile_task(
    tenant_id: int,
    knowledge_base_id: str,
    *,
    language: str = "en-US",
    force: bool = False,
    tracing: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> Task:
    """Create the Go-compatible debounced or force-run task envelope."""
    payload: dict[str, Any] = {
        "tenant_id": tenant_id,
        "knowledge_base_id": knowledge_base_id,
        "language": language,
        "force": force,
    }
    if tracing:
        payload.update({key: tracing[key] for key in _TRACING_KEYS if key in tracing})
    options = TaskOptions(
        queue=QUEUE_SUMMARY,
        max_retry=PROFILE_TASK_MAX_RETRIES,
        timeout_seconds=PROFILE_TASK_TIMEOUT_SECONDS,
    )
    if not force:
        bucket = int((time.time() if now is None else now) // PROFILE_DEBOUNCE_SECONDS)
        options = TaskOptions(
            task_id=f"kb-profile:{knowledge_base_id}:{bucket}",
            queue=QUEUE_SUMMARY,
            process_in_seconds=PROFILE_DEBOUNCE_SECONDS,
            max_retry=PROFILE_TASK_MAX_RETRIES,
            timeout_seconds=PROFILE_TASK_TIMEOUT_SECONDS,
        )
    return Task(
        type=TYPE_KNOWLEDGE_BASE_PROFILE,
        payload=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
        options=options,
    )


def request_knowledge_base_profile_refresh(
    enqueuer: ProfileTaskEnqueuer | None,
    knowledge_base: Mapping[str, Any] | None,
    *,
    force: bool = False,
    language: str = "en-US",
    tracing: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> bool:
    """Best-effort scheduling; profile generation never blocks ingestion."""
    if enqueuer is None or knowledge_base is None:
        return False
    try:
        tenant_id = int(knowledge_base.get("tenant_id") or 0)
    except (TypeError, ValueError):
        return False
    if (
        not knowledge_base.get("id")
        or isinstance(knowledge_base.get("tenant_id"), bool)
        or tenant_id <= 0
        or bool(knowledge_base.get("is_temporary"))
        or str(knowledge_base.get("type") or "") != "document"
    ):
        return False
    config = knowledge_base.get("profile_config")
    if isinstance(config, str):
        try:
            config = json.loads(config)
        except json.JSONDecodeError:
            config = None
    enabled = isinstance(config, Mapping) and config.get("enabled") is True
    if not force and not enabled:
        return False
    task = knowledge_base_profile_task(
        tenant_id,
        str(knowledge_base["id"]),
        language=language,
        force=force,
        tracing=tracing,
        now=now,
    )
    try:
        enqueuer.enqueue(task)
    except TaskIDConflictError:
        logger.debug(
            "knowledge-base profile refresh already queued for %s",
            knowledge_base.get("id"),
        )
        return True
    except Exception:
        logger.warning(
            "failed to enqueue knowledge-base profile refresh for %s",
            knowledge_base.get("id"),
            exc_info=True,
        )
        return False
    return True


def register_knowledge_base_profile_task(
    executor: SyncTaskExecutor,
    dependencies: KnowledgeBaseProfileTaskDependencies,
) -> None:
    """Attach task tracing and register the service handler with Lite workers."""

    def handle(_context: TaskExecutionContext, task: Task) -> None:
        trace_context = attach_traceparent(
            otel_context.get_current(), _traceparent(task.payload)
        )
        token = (
            otel_context.attach(trace_context) if trace_context is not None else None
        )
        try:
            dependencies.application.handle_task(task.payload)
        finally:
            if token is not None:
                otel_context.detach(token)

    executor.register_handler(TYPE_KNOWLEDGE_BASE_PROFILE, handle)


def _traceparent(raw_payload: bytes) -> str:
    try:
        payload = json.loads(raw_payload)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(payload, Mapping):
        return ""
    value = payload.get("lf_traceparent")
    return value if isinstance(value, str) else ""


__all__ = [
    "KnowledgeBaseProfileTaskDependencies",
    "PROFILE_DEBOUNCE_SECONDS",
    "PROFILE_TASK_MAX_RETRIES",
    "PROFILE_TASK_TIMEOUT_SECONDS",
    "QUEUE_SUMMARY",
    "TYPE_KNOWLEDGE_BASE_PROFILE",
    "knowledge_base_profile_task",
    "register_knowledge_base_profile_task",
    "request_knowledge_base_profile_refresh",
]
