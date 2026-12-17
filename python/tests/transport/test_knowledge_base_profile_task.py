import json

import pytest

from rag_agentic.transport.knowledge_base_profile_task import (
    PROFILE_DEBOUNCE_SECONDS,
    PROFILE_TASK_MAX_RETRIES,
    PROFILE_TASK_TIMEOUT_SECONDS,
    QUEUE_SUMMARY,
    TYPE_KNOWLEDGE_BASE_PROFILE,
    knowledge_base_profile_task,
    request_knowledge_base_profile_refresh,
)
from rag_agentic.transport.sync_task import TaskIDConflictError


def _kb(**overrides):
    values = {
        "id": "kb-1",
        "tenant_id": 7,
        "type": "document",
        "is_temporary": False,
        "profile_config": {"enabled": True},
    }
    values.update(overrides)
    return values


def test_profile_task_uses_debounce_bucket_queue_retry_and_timeout() -> None:
    task = knowledge_base_profile_task(
        7,
        "kb-1",
        language="vi-VN",
        now=120,
        tracing={"lf_traceparent": "trace", "other": "ignored"},
    )
    payload = json.loads(task.payload)

    assert task.type == TYPE_KNOWLEDGE_BASE_PROFILE
    assert payload == {
        "tenant_id": 7,
        "knowledge_base_id": "kb-1",
        "language": "vi-VN",
        "force": False,
        "lf_traceparent": "trace",
    }
    assert task.options.task_id == "kb-profile:kb-1:4"
    assert task.options.queue == QUEUE_SUMMARY
    assert task.options.process_in_seconds == PROFILE_DEBOUNCE_SECONDS
    assert task.options.max_retry == PROFILE_TASK_MAX_RETRIES
    assert task.options.timeout_seconds == PROFILE_TASK_TIMEOUT_SECONDS


def test_force_profile_task_bypasses_debounce_and_stable_task_id() -> None:
    task = knowledge_base_profile_task(7, "kb-1", force=True, now=120)

    assert task.options.task_id is None
    assert task.options.process_in_seconds is None
    assert task.options.queue == QUEUE_SUMMARY


@pytest.mark.parametrize(
    "knowledge_base",
    [
        None,
        _kb(type="faq"),
        _kb(is_temporary=True),
        _kb(profile_config={"enabled": False}),
        _kb(tenant_id=0),
    ],
)
def test_refresh_request_skips_ineligible_or_disabled_bases(knowledge_base) -> None:
    class Enqueuer:
        def enqueue(self, _task):
            raise AssertionError("ineligible profile must not enqueue")

    assert not request_knowledge_base_profile_refresh(Enqueuer(), knowledge_base)


def test_refresh_request_is_best_effort_and_deduplicates_task_id_conflict() -> None:
    class ConflictEnqueuer:
        def enqueue(self, _task):
            raise TaskIDConflictError("already scheduled")

    assert request_knowledge_base_profile_refresh(ConflictEnqueuer(), _kb(), now=900)

    class BrokenEnqueuer:
        def enqueue(self, _task):
            raise RuntimeError("queue unavailable")

    assert not request_knowledge_base_profile_refresh(
        BrokenEnqueuer(), _kb(), force=True
    )
