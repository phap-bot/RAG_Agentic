from contextlib import contextmanager
from datetime import datetime, timezone

import pytest

from rag_agentic.application.knowledge_chunking import PersistedKnowledgeChunk
from rag_agentic.application.repository.chunk_ingest import SQLChunkWriter


class RecordingSession:
    def __init__(self, owner):
        self.owner = owner

    def execute(self, statement, parameters):
        self.owner.calls.append((str(statement), parameters))
        if self.owner.fail_on_call == len(self.owner.calls):
            raise RuntimeError("database insert failed")


class RecordingSessions:
    def __init__(self, fail_on_call=None):
        self.calls = []
        self.transactions = 0
        self.rolled_back = False
        self.fail_on_call = fail_on_call

    @contextmanager
    def begin(self):
        self.transactions += 1
        try:
            yield RecordingSession(self)
        except Exception:
            self.rolled_back = True
            raise


def chunk(index=0, **values):
    fields = {
        "id": f"chunk-{index}",
        "tenant_id": 7,
        "knowledge_id": "doc-1",
        "knowledge_base_id": "kb-1",
        "content": "body",
        "context_header": "# Heading",
        "chunk_index": index,
        "start_at": 0,
        "end_at": 4,
        "chunk_type": "text",
        "parent_chunk_id": "",
        "pre_chunk_id": "",
        "next_chunk_id": "",
        "source_locators": ({"type": "pdf", "page": 2},),
        "is_enabled": True,
        "flags": 0,
        "status": 0,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    return PersistedKnowledgeChunk(**(fields | values))


def test_create_chunks_inserts_bounded_batches_in_one_transaction():
    sessions = RecordingSessions()
    writer = SQLChunkWriter(sessions, batch_size=2)

    writer.create_chunks([chunk(index) for index in range(5)])

    assert sessions.transactions == 1
    assert [len(parameters) for _, parameters in sessions.calls] == [2, 2, 1]
    assert all("INSERT INTO chunks" in sql for sql, _ in sessions.calls)
    assert [row["id"] for _, batch in sessions.calls for row in batch] == [
        f"chunk-{index}" for index in range(5)
    ]


def test_create_chunks_preserves_source_locators_and_go_ingest_defaults():
    sessions = RecordingSessions()
    writer = SQLChunkWriter(sessions)

    writer.create_chunks([chunk(content="A\x00\ud800B")])

    row = sessions.calls[0][1][0]
    assert row["content"] == "AB"
    assert row["context_header"] == "# Heading"
    assert row["source_content"] == ""
    assert row["content_revision"] == 0
    assert row["index_status"] == "ready"
    assert row["source_locators"] == [{"type": "pdf", "page": 2}]
    assert row["created_at"].tzinfo is timezone.utc


def test_create_chunks_empty_input_does_not_open_transaction():
    sessions = RecordingSessions()
    SQLChunkWriter(sessions).create_chunks([])

    assert sessions.transactions == 0
    assert sessions.calls == []


def test_create_chunks_propagates_insert_failure_for_transaction_rollback():
    sessions = RecordingSessions(fail_on_call=2)
    writer = SQLChunkWriter(sessions, batch_size=1)

    with pytest.raises(RuntimeError, match="database insert failed"):
        writer.create_chunks([chunk(0), chunk(1), chunk(2)])

    assert sessions.transactions == 1
    assert len(sessions.calls) == 2
    assert sessions.rolled_back
