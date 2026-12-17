"""Stateful knowledge post-process orchestration.

The Go service owns this workflow today. This Python handler ports its state
gates and task/counter handoff while keeping database transactions and model
configuration resolution behind explicit injected interfaces.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, Protocol

from rag_agentic.application.image_task_lifecycle import SkipRetryError
from rag_agentic.application.knowledge_post_process_fanout import (
    PostProcessFanoutResult,
    TaskEnqueuer,
    enqueue_post_process_tasks,
)
from rag_agentic.application.knowledge_post_process_plan import (
    KnowledgePostProcessPlan,
    plan_knowledge_post_process,
)
from rag_agentic.application.knowledge_post_process_state import (
    PARSE_STATUS_CANCELLED,
    PARSE_STATUS_DELETING,
    PostProcessAction,
    decide_post_process_action,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.transport.knowledge_post_process_tasks import (
    PostProcessTaskContext,
    wiki_ingest_trigger_task,
)

POST_PROCESS_CHUNK_TYPES = ("text", "image_ocr", "image_caption")
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class KnowledgePostProcessPolicy:
    summary_enabled: bool
    question_generation_enabled: bool
    needs_embedding_model: bool
    graph_enabled: bool
    wiki_auto_generate_enabled: bool
    wiki_indexing_enabled: bool
    auto_tag_enabled: bool
    knowledge_base_type: str = "document"
    question_count: int = 0


class PostProcessRepository(Protocol):
    """Persistence boundary; state handoffs must be atomic compare-and-swap."""

    def get_knowledge_by_id_only(
        self, knowledge_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_knowledge_base_by_id_only(
        self, knowledge_base_id: str
    ) -> Mapping[str, Any] | None: ...

    def list_chunks_by_knowledge_id_and_types(
        self, tenant_id: int, knowledge_id: str, chunk_types: Sequence[str]
    ) -> Sequence[ChunkRecord | None]: ...

    def complete_processing_without_subtasks(
        self, tenant_id: int, knowledge_id: str
    ) -> bool: ...

    def set_finalizing(
        self, tenant_id: int, knowledge_id: str, expected_subtasks: int
    ) -> bool: ...

    def seed_finalizing_with_wiki_op(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        expected_subtasks: int,
        pending_op: Mapping[str, Any],
    ) -> bool: ...

    def release_subtask_slot(
        self, tenant_id: int, knowledge_id: str, attempt: int
    ) -> None: ...

    def update_summary_status(
        self, tenant_id: int, knowledge_id: str, status: str
    ) -> None: ...


PolicyResolver = Callable[
    [Mapping[str, Any], Mapping[str, Any]], KnowledgePostProcessPolicy
]
LatestAttempt = Callable[[str], int]
KnowledgeValidator = Callable[[Mapping[str, Any], Mapping[str, Any]], None]
ProfileRefreshRequester = Callable[[Mapping[str, Any], str, Mapping[str, Any]], None]


@dataclass(frozen=True, slots=True)
class KnowledgePostProcessDependencies:
    repository: PostProcessRepository
    task_enqueuer: TaskEnqueuer | None
    resolve_policy: PolicyResolver
    latest_attempt: LatestAttempt | None = None
    validate_knowledge: KnowledgeValidator | None = None
    request_knowledge_base_profile_refresh: ProfileRefreshRequester | None = None
    release_attempts: int = 3
    release_backoff_seconds: float = 0.2
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True, slots=True)
class KnowledgePostProcessResult:
    action: PostProcessAction | str
    attempt: int = 0
    plan: KnowledgePostProcessPlan | None = None
    fanout: PostProcessFanoutResult | None = None
    completed: bool = False


def handle_knowledge_post_process_task(
    raw_payload: bytes | str,
    dependencies: KnowledgePostProcessDependencies,
) -> KnowledgePostProcessResult:
    """Run the post-process state machine for one queued payload."""
    payload = _decode_payload(raw_payload)
    tenant_id = _required_int(payload, "tenant_id")
    knowledge_id = _required_string(payload, "knowledge_id")
    knowledge_base_id = _required_string(payload, "knowledge_base_id")
    if tenant_id <= 0:
        raise SkipRetryError("postprocess tenant binding changed")

    repository = dependencies.repository
    knowledge = repository.get_knowledge_by_id_only(knowledge_id)
    if knowledge is None:
        return KnowledgePostProcessResult(action="knowledge_missing")
    _validate_binding(
        knowledge,
        tenant_id=tenant_id,
        knowledge_id=knowledge_id,
        knowledge_base_id=knowledge_base_id,
    )
    if dependencies.validate_knowledge is not None:
        dependencies.validate_knowledge(knowledge, payload)

    kb = repository.get_knowledge_base_by_id_only(knowledge_base_id)
    if kb is None:
        raise LookupError(f"get knowledge base {knowledge_base_id}: not found")
    if (
        _value(kb, "id") != knowledge_base_id
        or _int_value(kb, "tenant_id") != tenant_id
    ):
        raise SkipRetryError("postprocess task KB owner changed")

    attempt = _int_value(payload, "attempt")
    if attempt <= 0 and dependencies.latest_attempt is not None:
        attempt = max(0, dependencies.latest_attempt(knowledge_id))
    elif (
        attempt > 0
        and dependencies.latest_attempt is not None
        and dependencies.latest_attempt(knowledge_id) > attempt
    ):
        return KnowledgePostProcessResult(action="attempt_superseded", attempt=attempt)

    parse_status = str(_value(knowledge, "parse_status") or "")
    if parse_status in {PARSE_STATUS_CANCELLED, PARSE_STATUS_DELETING}:
        return KnowledgePostProcessResult(
            action=PostProcessAction.SKIP_ABORTED, attempt=attempt
        )

    policy = dependencies.resolve_policy(knowledge, kb)
    chunks = repository.list_chunks_by_knowledge_id_and_types(
        tenant_id, knowledge_id, POST_PROCESS_CHUNK_TYPES
    )
    _validate_chunks(chunks, tenant_id, knowledge_id, knowledge_base_id)
    plan = plan_knowledge_post_process(
        chunks,
        summary_enabled=policy.summary_enabled,
        question_generation_enabled=policy.question_generation_enabled,
        needs_embedding_model=policy.needs_embedding_model,
        graph_enabled=policy.graph_enabled,
        wiki_auto_generate_enabled=policy.wiki_auto_generate_enabled,
        auto_tag_enabled=policy.auto_tag_enabled,
        knowledge_base_type=policy.knowledge_base_type,
        question_count=policy.question_count,
    )
    action = decide_post_process_action(
        parse_status,
        expected_subtasks=plan.expected_subtasks,
        wiki_enabled=policy.wiki_indexing_enabled,
    )

    if action is PostProcessAction.SKIP_ABORTED:
        return KnowledgePostProcessResult(action=action, attempt=attempt, plan=plan)
    if action is PostProcessAction.RETRY_WIKI_TRIGGER:
        _enqueue_wiki_retry(payload, dependencies.task_enqueuer)
        return KnowledgePostProcessResult(action=action, attempt=attempt, plan=plan)
    if action is PostProcessAction.SKIP_NON_PROCESSING:
        return KnowledgePostProcessResult(action=action, attempt=attempt, plan=plan)
    if action is PostProcessAction.COMPLETE_WITHOUT_SUBTASKS:
        completed = repository.complete_processing_without_subtasks(
            tenant_id, knowledge_id
        )
        if completed:
            _request_profile_refresh(dependencies, kb, payload)
        return KnowledgePostProcessResult(
            action=action, attempt=attempt, plan=plan, completed=completed
        )

    wiki_slot_owned = False
    if plan.will_spawn_wiki:
        promoted = repository.seed_finalizing_with_wiki_op(
            tenant_id,
            knowledge_id,
            knowledge_base_id,
            plan.expected_subtasks,
            _wiki_pending_op(payload, attempt),
        )
        wiki_slot_owned = promoted
    else:
        promoted = repository.set_finalizing(
            tenant_id, knowledge_id, plan.expected_subtasks
        )
    if not promoted:
        return KnowledgePostProcessResult(
            action="knowledge_no_longer_processing", attempt=attempt, plan=plan
        )

    try:
        repository.update_summary_status(
            tenant_id,
            knowledge_id,
            "pending" if plan.will_spawn_summary else "none",
        )
    except Exception:
        logger.warning(
            "Failed to update summary status before fan-out tenant=%d knowledge=%s",
            tenant_id,
            knowledge_id,
            exc_info=True,
        )

    task_context = PostProcessTaskContext(
        tenant_id=tenant_id,
        knowledge_base_id=knowledge_base_id,
        knowledge_id=knowledge_id,
        language=str(_value(payload, "language") or ""),
        attempt=attempt,
        tracing=_tracing_fields(payload),
    )
    fanout = enqueue_post_process_tasks(
        plan,
        task_context,
        enqueuer=dependencies.task_enqueuer,
        summary_model_id=str(_value(kb, "summary_model_id") or ""),
        wiki_slot_owned=wiki_slot_owned,
    )
    if plan.will_spawn_summary and not fanout.summary_enqueued:
        try:
            repository.update_summary_status(tenant_id, knowledge_id, "failed")
        except Exception:
            logger.warning(
                "Failed to mark summary generation failed tenant=%d knowledge=%s",
                tenant_id,
                knowledge_id,
                exc_info=True,
            )
    for _ in range(fanout.unowned_slots):
        # The repository implementation must detach from request cancellation,
        # retry transient failures, and fence the release by parse attempt.
        _release_slot_with_retry(
            repository,
            tenant_id=tenant_id,
            knowledge_id=knowledge_id,
            attempt=attempt,
            max_attempts=dependencies.release_attempts,
            backoff_seconds=dependencies.release_backoff_seconds,
            sleep=dependencies.sleep,
        )
    if fanout.wiki_slot_owned and fanout.wiki_enqueue_error is not None:
        raise RuntimeError(
            f"enqueue wiki ingest trigger: {fanout.wiki_enqueue_error}"
        ) from fanout.wiki_enqueue_error
    _request_profile_refresh(dependencies, kb, payload)
    return KnowledgePostProcessResult(
        action=action, attempt=attempt, plan=plan, fanout=fanout
    )


def _validate_binding(
    knowledge: Mapping[str, Any],
    *,
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
) -> None:
    if (
        _value(knowledge, "id") != knowledge_id
        or _int_value(knowledge, "tenant_id") != tenant_id
        or _value(knowledge, "knowledge_base_id") != knowledge_base_id
    ):
        raise SkipRetryError("processing task binding changed")


def _validate_chunks(
    chunks: Sequence[ChunkRecord | None],
    tenant_id: int,
    knowledge_id: str,
    knowledge_base_id: str,
) -> None:
    for chunk in chunks:
        if (
            chunk is None
            or chunk.tenant_id != tenant_id
            or chunk.knowledge_id != knowledge_id
            or chunk.knowledge_base_id != knowledge_base_id
        ):
            raise SkipRetryError("postprocess chunk binding changed")


def _request_profile_refresh(
    dependencies: KnowledgePostProcessDependencies,
    knowledge_base: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> None:
    requester = dependencies.request_knowledge_base_profile_refresh
    if requester is None:
        return
    tracing = _tracing_fields(payload)
    try:
        requester(
            knowledge_base,
            str(_value(payload, "language") or "en-US"),
            tracing,
        )
    except Exception:
        logger.warning(
            "Failed to request knowledge-base profile refresh for %s",
            _value(knowledge_base, "id"),
            exc_info=True,
        )


def _wiki_pending_op(payload: Mapping[str, Any], attempt: int) -> dict[str, Any]:
    op: dict[str, Any] = {
        "op": "ingest",
        "knowledge_id": _value(payload, "knowledge_id"),
    }
    _add_omitempty(op, "language", _value(payload, "language"))
    _add_omitempty(op, "attempt", attempt)
    return op


def _release_slot_with_retry(
    repository: PostProcessRepository,
    *,
    tenant_id: int,
    knowledge_id: str,
    attempt: int,
    max_attempts: int,
    backoff_seconds: float,
    sleep: Callable[[float], None],
) -> None:
    if max_attempts <= 0:
        raise ValueError("subtask release attempts must be positive")
    last_error: Exception | None = None
    for release_attempt in range(1, max_attempts + 1):
        try:
            repository.release_subtask_slot(tenant_id, knowledge_id, attempt)
            return
        except Exception as error:
            last_error = error
            if release_attempt < max_attempts:
                sleep(release_attempt * backoff_seconds)
    logger.error(
        "Failed to release post-process slot after %d attempts "
        "tenant=%d knowledge=%s attempt=%d error=%s",
        max_attempts,
        tenant_id,
        knowledge_id,
        attempt,
        last_error,
    )


def _enqueue_wiki_retry(
    payload: Mapping[str, Any], enqueuer: TaskEnqueuer | None
) -> None:
    if enqueuer is None:
        raise RuntimeError("retry wiki ingest trigger: task enqueuer is unavailable")
    context = PostProcessTaskContext(
        tenant_id=_required_int(payload, "tenant_id"),
        knowledge_base_id=_required_string(payload, "knowledge_base_id"),
        knowledge_id=_required_string(payload, "knowledge_id"),
        language=str(_value(payload, "language") or ""),
        attempt=_int_value(payload, "attempt"),
        tracing=_tracing_fields(payload),
    )
    enqueuer.enqueue(wiki_ingest_trigger_task(context))


def _decode_payload(raw: bytes | str) -> dict[str, Any]:
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError(
            f"unmarshal knowledge post process payload: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise ValueError(
            "unmarshal knowledge post process payload: expected a JSON object"
        )
    return dict(payload)


def _required_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"knowledge post process payload field {key!r} must be an integer"
        )
    return value


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"knowledge post process payload field {key!r} must be a non-empty string"
        )
    return value


def _int_value(mapping: Mapping[str, Any], key: str) -> int:
    value = mapping.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _value(mapping: Mapping[str, Any], key: str) -> Any:
    return mapping.get(key)


def _tracing_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: payload[key]
        for key in (
            "lf_trace_id",
            "lf_parent_obs_id",
            "lf_traceparent",
            "lf_user_id",
            "lf_session_id",
        )
        if payload.get(key)
    }


def _add_omitempty(payload: dict[str, Any], key: str, value: Any) -> None:
    if value:
        payload[key] = value


__all__ = [
    "KnowledgePostProcessDependencies",
    "KnowledgePostProcessPolicy",
    "KnowledgePostProcessResult",
    "PostProcessRepository",
    "handle_knowledge_post_process_task",
]
