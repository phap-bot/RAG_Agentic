from datetime import timedelta

from rag_agentic.transport.document_process_task import (
    DOCUMENT_PROCESS_MAX_RETRIES,
    DOCUMENT_PROCESS_TIMEOUT_SECONDS,
    QUEUE_DOCUMENT_PROCESS,
    TYPE_DOCUMENT_PROCESS,
    document_process_task,
)


def test_document_process_task_uses_go_task_type_queue_and_retry_policy():
    payload = b'{"knowledge_id":"knowledge-1"}'
    task = document_process_task(payload, task_id="parse-1")

    assert task.type == "document:process" == TYPE_DOCUMENT_PROCESS
    assert task.payload == payload
    assert task.options.task_id == "parse-1"
    assert task.options.queue == "default" == QUEUE_DOCUMENT_PROCESS
    assert task.options.max_retry == 3 == DOCUMENT_PROCESS_MAX_RETRIES
    assert task.options.timeout_seconds == timedelta(hours=2).total_seconds()
    assert task.options.timeout_seconds == DOCUMENT_PROCESS_TIMEOUT_SECONDS

