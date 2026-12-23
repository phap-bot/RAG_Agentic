import pytest

from rag_agentic.application.agent_knowledge_snapshot import (
    AGENT_KB_METADATA_BATCH_SIZE,
    AgentKnowledgeBaseSnapshot,
    KnowledgeBaseSnapshotLookupError,
)


class KnowledgeBaseRepository:
    def __init__(self, rows=(), *, fail_batch=False):
        self.rows = {row["id"]: row for row in rows}
        self.fail_batch = fail_batch
        self.batch_calls = []
        self.tenant_calls = []
        self.tenant_scoped_calls = []
        self.by_id_only_calls = []

    def get_knowledge_bases_by_ids_only(self, knowledge_base_ids):
        ids = tuple(knowledge_base_ids)
        self.batch_calls.append(ids)
        if self.fail_batch:
            raise RuntimeError("batch unavailable")
        return tuple(self.rows[kb_id] for kb_id in ids if kb_id in self.rows)

    def get_knowledge_base_by_id(self, knowledge_base_id):
        self.tenant_calls.append(knowledge_base_id)
        return self.rows.get(knowledge_base_id)

    def get_knowledge_base_by_id_for_tenant(self, knowledge_base_id, tenant_id):
        self.tenant_scoped_calls.append((knowledge_base_id, tenant_id))
        row = self.rows.get(knowledge_base_id)
        return row if row is not None and row.get("tenant_id") == tenant_id else None

    def get_knowledge_base_by_id_only(self, knowledge_base_id):
        self.by_id_only_calls.append(knowledge_base_id)
        return self.rows.get(knowledge_base_id)


class PartialBatchFailureRepository(KnowledgeBaseRepository):
    def get_knowledge_bases_by_ids_only(self, knowledge_base_ids):
        ids = tuple(knowledge_base_ids)
        self.batch_calls.append(ids)
        if len(self.batch_calls) == 1:
            raise RuntimeError("first batch unavailable")
        return tuple(self.rows[kb_id] for kb_id in ids if kb_id in self.rows)


def test_snapshot_batches_ids_and_treats_successful_batch_as_authoritative():
    repository = KnowledgeBaseRepository([{"id": "kb-1", "name": "one"}])

    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ["kb-1", "missing", "kb-1"])

    assert snapshot.resolve("kb-1", tenant_scoped=True) == {"id": "kb-1", "name": "one"}
    with pytest.raises(KnowledgeBaseSnapshotLookupError, match="not returned by the metadata batch"):
        snapshot.resolve("missing", tenant_scoped=False)
    assert repository.batch_calls == [("kb-1", "missing")]
    assert repository.tenant_calls == []
    assert repository.by_id_only_calls == []


def test_snapshot_splits_large_metadata_batches():
    ids = [f"kb-{index}" for index in range(AGENT_KB_METADATA_BATCH_SIZE + 2)]
    repository = KnowledgeBaseRepository({"id": kb_id} for kb_id in ids)

    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ids)

    assert [len(batch) for batch in repository.batch_calls] == [500, 2]
    assert snapshot.resolve(ids[-1], tenant_scoped=True) == {"id": ids[-1]}
    assert repository.tenant_calls == []


def test_failed_batch_falls_back_to_matching_lookup_and_caches_success():
    repository = KnowledgeBaseRepository([{"id": "kb-1", "name": "one"}], fail_batch=True)
    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ["kb-1"])

    assert snapshot.resolve("kb-1", tenant_scoped=True) == {"id": "kb-1", "name": "one"}
    assert snapshot.resolve("kb-1", tenant_scoped=True) == {"id": "kb-1", "name": "one"}
    assert repository.tenant_calls == ["kb-1"]
    assert repository.by_id_only_calls == []


def test_partial_batch_failure_keeps_successful_batches_and_falls_back_for_failed_batch():
    ids = [f"kb-{index}" for index in range(AGENT_KB_METADATA_BATCH_SIZE + 1)]
    repository = PartialBatchFailureRepository([{"id": ids[-1]}])
    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ids)

    assert snapshot.resolve(ids[-1], tenant_scoped=True) == {"id": ids[-1]}
    assert snapshot.resolve(ids[0], tenant_scoped=True) is None
    assert repository.tenant_calls == [ids[0]]
    assert [len(batch) for batch in repository.batch_calls] == [500, 1]


def test_fallback_uses_id_only_for_pre_authorized_tool_scope():
    repository = KnowledgeBaseRepository([{"id": "shared-kb", "tenant_id": 42}], fail_batch=True)
    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ["shared-kb"])

    assert snapshot.resolve("shared-kb", tenant_scoped=False) == {
        "id": "shared-kb",
        "tenant_id": 42,
    }
    assert repository.tenant_calls == []
    assert repository.by_id_only_calls == ["shared-kb"]


def test_fallback_uses_resolved_source_tenant_for_shared_prompt_kb():
    repository = KnowledgeBaseRepository(
        [{"id": "shared-kb", "tenant_id": 42}], fail_batch=True
    )
    snapshot = AgentKnowledgeBaseSnapshot.load(repository, ["shared-kb"])

    assert snapshot.resolve(
        "shared-kb", tenant_scoped=True, tenant_id=42
    ) == {"id": "shared-kb", "tenant_id": 42}
    assert repository.tenant_scoped_calls == [("shared-kb", 42)]
    assert repository.tenant_calls == []


def test_empty_or_unavailable_repository_enables_fallback_without_batch_call():
    empty = KnowledgeBaseRepository()
    snapshot = AgentKnowledgeBaseSnapshot.load(empty, [])
    unavailable = AgentKnowledgeBaseSnapshot.load(None, ["kb-1"])

    assert snapshot.resolve("kb-1", tenant_scoped=True) is None
    with pytest.raises(KnowledgeBaseSnapshotLookupError, match="repository is unavailable"):
        unavailable.resolve("kb-1", tenant_scoped=False)
    assert empty.batch_calls == []
