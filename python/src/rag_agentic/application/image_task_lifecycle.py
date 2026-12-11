"""Retry, finalization, and orphan policies for image multimodal tasks.

Ported from ``ImageMultimodalService.Handle`` and its task helpers. Queue
specific retry counters are supplied as data so the policy works with both
native workers and the synchronous task executor.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.http_transport import HTTPError


class SkipRetryError(RuntimeError):
    """Permanent VLM failure that the task runner should archive immediately."""


class KnowledgeNotFoundError(LookupError):
    """Knowledge row no longer exists while a queued image task remains."""


class KnowledgeBaseNotFoundError(LookupError):
    """Knowledge-base row no longer exists while a queued image task remains."""


class KnowledgeRepository(Protocol):
    def get_knowledge_by_id_only(self, knowledge_id: str) -> Mapping[str, object]: ...


class KnowledgeBaseRepository(Protocol):
    def get_knowledge_base_by_id_only(
        self, knowledge_base_id: str
    ) -> Mapping[str, object] | None: ...


@dataclass(frozen=True, slots=True)
class RetryMetadata:
    retried: int
    max_retry: int


def is_permanent_vlm_failure(error: BaseException | None) -> bool:
    """Classify permanent client/setup failures separately from transient ones."""
    for candidate in _exception_chain(error):
        if isinstance(candidate, HTTPError):
            status = candidate.status
            if status in {408, 429} or status >= 500:
                return False
            if status >= 400:
                return True
        if isinstance(candidate, TransportError):
            return candidate.op == "send request"
    return False


def wrap_skip_retry(error: BaseException | None) -> BaseException | None:
    """Wrap permanent failures while preserving their original exception chain."""
    if error is None or isinstance(error, SkipRetryError):
        return error
    if not is_permanent_vlm_failure(error):
        return error
    wrapped = SkipRetryError(str(error))
    wrapped.__cause__ = error
    return wrapped


def is_final_task_attempt(
    *,
    native_retry_count: int | None = None,
    native_max_retry: int | None = None,
    fallback: RetryMetadata | None = None,
) -> bool:
    """Use native queue metadata when complete, otherwise the fallback pair."""
    if native_retry_count is not None and native_max_retry is not None:
        return native_retry_count >= native_max_retry
    if fallback is None:
        return False
    return fallback.retried >= fallback.max_retry


def should_finalize_image_task(
    error: BaseException | None, *, is_final_attempt: bool = False
) -> bool:
    """Finalize success, final-attempt failure, and permanent SkipRetry failure."""
    return error is None or is_final_attempt or _has_skip_retry(error)


def should_drop_orphaned_multimodal(
    payload: Mapping[str, object],
    *,
    knowledge_repository: KnowledgeRepository | None = None,
    knowledge_base_repository: KnowledgeBaseRepository | None = None,
) -> bool:
    """Drop cancelled/deleting work and tasks whose parent rows were removed."""
    knowledge_id = str(payload.get("knowledge_id", ""))
    if knowledge_id and knowledge_repository is not None:
        try:
            knowledge = knowledge_repository.get_knowledge_by_id_only(knowledge_id)
        except Exception as error:
            if _has_exception_type(error, KnowledgeNotFoundError):
                return True
            raise
        if knowledge.get("parse_status") in {"cancelled", "deleting"}:
            return True

    knowledge_base_id = str(payload.get("knowledge_base_id", ""))
    if knowledge_base_id and knowledge_base_repository is not None:
        try:
            knowledge_base = knowledge_base_repository.get_knowledge_base_by_id_only(
                knowledge_base_id
            )
        except Exception as error:
            if _has_exception_type(error, KnowledgeBaseNotFoundError):
                return True
            raise
        if knowledge_base is None:
            return True
    return False


def _exception_chain(error: BaseException | None):
    seen: set[int] = set()
    current = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _has_skip_retry(error: BaseException) -> bool:
    return any(isinstance(item, SkipRetryError) for item in _exception_chain(error))


def _has_exception_type(error: BaseException, error_type: type[BaseException]) -> bool:
    return any(isinstance(item, error_type) for item in _exception_chain(error))
