from rag_agentic.application.image_task_lifecycle import (
    KnowledgeBaseNotFoundError,
    KnowledgeNotFoundError,
    RetryMetadata,
    SkipRetryError,
    is_final_task_attempt,
    is_permanent_vlm_failure,
    should_drop_orphaned_multimodal,
    should_finalize_image_task,
    wrap_skip_retry,
)
from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.http_transport import HTTPError


def test_classifies_vlm_errors_using_http_and_transport_semantics():
    cases = [
        (None, False),
        (RuntimeError("unknown"), False),
        (HTTPError(401, "bad key", {}), True),
        (HTTPError(413, "too large", {}), True),
        (HTTPError(408, "timeout", {}), False),
        (HTTPError(429, "rate limited", {}), False),
        (HTTPError(500, "server", {}), False),
        (HTTPError(503, "unavailable", {}), False),
        (TransportError("send request", ConnectionError("refused")), True),
        (TransportError("read response", OSError("eof")), False),
    ]
    for error, expected in cases:
        assert is_permanent_vlm_failure(error) is expected

    wrapped = RuntimeError("VLM request failed")
    wrapped.__cause__ = HTTPError(401, "bad key", {})
    assert is_permanent_vlm_failure(wrapped)


def test_skip_retry_wrap_preserves_cause_and_retryable_errors():
    permanent = HTTPError(401, "bad key", {})
    wrapped = wrap_skip_retry(permanent)
    assert isinstance(wrapped, SkipRetryError)
    assert wrapped.__cause__ is permanent
    assert isinstance(wrap_skip_retry(HTTPError(503, "server", {})), HTTPError)
    assert wrap_skip_retry(None) is None


def test_final_retry_policy_prefers_native_metadata_and_finalizes_permanent_errors():
    assert not is_final_task_attempt()
    assert is_final_task_attempt(native_retry_count=5, native_max_retry=5)
    assert not is_final_task_attempt(native_retry_count=4, native_max_retry=5)
    assert is_final_task_attempt(
        native_retry_count=1,
        native_max_retry=3,
        fallback=RetryMetadata(retried=3, max_retry=3),
    ) is False
    assert is_final_task_attempt(fallback=RetryMetadata(retried=3, max_retry=3))
    assert should_finalize_image_task(None)
    assert not should_finalize_image_task(RuntimeError("retry"))
    assert should_finalize_image_task(RuntimeError("retry"), is_final_attempt=True)
    assert should_finalize_image_task(SkipRetryError("permanent"))


class KnowledgeRepo:
    def __init__(self, row=None, error=None):
        self.row = row
        self.error = error

    def get_knowledge_by_id_only(self, _knowledge_id):
        if self.error:
            raise self.error
        return self.row


class KnowledgeBaseRepo:
    def __init__(self, row=None, error=None):
        self.row = row
        self.error = error

    def get_knowledge_base_by_id_only(self, _knowledge_base_id):
        if self.error:
            raise self.error
        return self.row


def test_drops_missing_or_cancelled_knowledge_and_missing_kb():
    payload = {"knowledge_id": "k", "knowledge_base_id": "kb"}
    missing_knowledge = RuntimeError("lookup failed")
    missing_knowledge.__cause__ = KnowledgeNotFoundError()
    assert should_drop_orphaned_multimodal(
        payload,
        knowledge_repository=KnowledgeRepo(error=missing_knowledge),
        knowledge_base_repository=KnowledgeBaseRepo({"id": "kb"}),
    )
    for status in ("cancelled", "deleting"):
        assert should_drop_orphaned_multimodal(
            payload,
            knowledge_repository=KnowledgeRepo({"parse_status": status}),
            knowledge_base_repository=KnowledgeBaseRepo({"id": "kb"}),
        )
    assert should_drop_orphaned_multimodal(
        payload,
        knowledge_repository=KnowledgeRepo({"parse_status": "processing"}),
        knowledge_base_repository=KnowledgeBaseRepo(error=KnowledgeBaseNotFoundError()),
    )


def test_orphan_check_propagates_transient_repository_errors_and_skips_empty_ids():
    payload = {"knowledge_id": "k", "knowledge_base_id": "kb"}
    transient = ConnectionError("database unavailable")
    try:
        should_drop_orphaned_multimodal(
            payload, knowledge_repository=KnowledgeRepo(error=transient)
        )
    except ConnectionError as error:
        assert error is transient
    else:
        raise AssertionError("transient repository errors must propagate")

    assert not should_drop_orphaned_multimodal(
        {"knowledge_id": "", "knowledge_base_id": ""}
    )
