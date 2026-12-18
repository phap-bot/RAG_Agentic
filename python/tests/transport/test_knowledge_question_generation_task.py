from datetime import timedelta

from rag_agentic.transport.knowledge_post_process_tasks import (
    QUEUE_QUESTION,
    TYPE_QUESTION_GENERATION,
)
from rag_agentic.transport.knowledge_question_generation_task import (
    QUESTION_GENERATION_MAX_RETRIES,
    QUESTION_GENERATION_TIMEOUT_SECONDS,
    question_generation_task,
)


def test_question_task_uses_go_queue_retry_and_timeout_contract():
    payload = b'{"tenant_id":7,"chunk_ids":["c1"]}'

    task = question_generation_task(payload)

    assert task.type == TYPE_QUESTION_GENERATION == "question:generation"
    assert task.options.queue == QUEUE_QUESTION == "question"
    assert task.options.max_retry == QUESTION_GENERATION_MAX_RETRIES == 3
    assert task.options.timeout_seconds == QUESTION_GENERATION_TIMEOUT_SECONDS
    assert task.options.timeout_seconds == timedelta(minutes=30).total_seconds()
