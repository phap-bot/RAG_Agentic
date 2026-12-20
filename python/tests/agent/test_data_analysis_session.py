from __future__ import annotations

from io import BytesIO

import pytest

from rag_agentic.agent.data_analysis_session import (
    DataAnalysisAccessError,
    DataAnalysisSession,
)
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget


class _Knowledge:
    def __init__(self, record: dict[str, str]) -> None:
        self.record = record

    def get_knowledge_by_id_only(self, knowledge_id: str):
        return self.record if self.record["id"] == knowledge_id else None


class _Files:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.open_count = 0

    def get_file(self, _reference: str):
        self.open_count += 1
        return BytesIO(self.content)


class _TagLookup:
    def __init__(self, allowed: set[str]) -> None:
        self.allowed = allowed

    def knowledge_ids_matching_tags(
        self, knowledge_id: str, _tag_ids: tuple[str, ...]
    ) -> bool:
        return knowledge_id in self.allowed


def _record(**overrides: str) -> dict[str, str]:
    return {
        "id": "doc-1",
        "knowledge_base_id": "kb-1",
        "file_path": "local://dataset.csv",
        "file_type": "csv",
        **overrides,
    }


def test_loads_csv_caches_table_and_executes_guarded_query() -> None:
    files = _Files(b"name,amount\nAda,12\nLin,7\n")
    session = DataAnalysisSession(
        _Knowledge(_record()), lambda _: files, session_id="turn-1"
    )
    try:
        schema = session.load_csv("doc-1")
        assert schema.row_count == 2
        assert [column.name for column in schema.columns] == ["name", "amount"]
        assert "Table name: dataset" in schema.description()
        assert session.query(
            "doc-1", "SELECT name, amount FROM dataset ORDER BY name"
        ) == [
            {"name": "Ada", "amount": "12"},
            {"name": "Lin", "amount": "7"},
        ]
        assert files.open_count == 1
    finally:
        session.cleanup()


def test_legacy_csv_is_transcoded_before_duckdb_load() -> None:
    files = _Files("姓名,城市\n张三,北京\n".encode("gb18030"))
    session = DataAnalysisSession(_Knowledge(_record()), lambda _: files)
    try:
        rows = session.query("doc-1", "SELECT * FROM dataset")
        assert rows == [{"姓名": "张三", "城市": "北京"}]
    finally:
        session.cleanup()


def test_scope_denial_happens_before_opening_document() -> None:
    files = _Files(b"name\nAda\n")
    scope = KnowledgeSearchTarget(
        knowledge_base_id="kb-1", tenant_id=1, knowledge_ids=("other-doc",)
    )
    session = DataAnalysisSession(
        _Knowledge(_record()), lambda _: files, search_targets=(scope,)
    )
    try:
        with pytest.raises(DataAnalysisAccessError, match="current Agent search scope"):
            session.load_csv("doc-1")
        assert files.open_count == 0
    finally:
        session.cleanup()


def test_tag_scope_only_authorizes_documents_matching_tag() -> None:
    files = _Files(b"name\nAda\n")
    scope = KnowledgeSearchTarget(
        knowledge_base_id="kb-1", tenant_id=1, tag_ids=("tag-1",)
    )
    session = DataAnalysisSession(
        _Knowledge(_record()),
        lambda _: files,
        search_targets=(scope,),
        tag_lookup=_TagLookup({"doc-1"}),
    )
    try:
        assert session.load_csv("doc-1").row_count == 1
    finally:
        session.cleanup()


def test_document_whitelist_and_tags_are_intersected() -> None:
    files = _Files(b"name\nAda\n")
    scope = KnowledgeSearchTarget(
        knowledge_base_id="kb-1",
        tenant_id=1,
        knowledge_ids=("other-doc",),
        tag_ids=("tag-1",),
    )
    session = DataAnalysisSession(
        _Knowledge(_record()),
        lambda _: files,
        search_targets=(scope,),
        tag_lookup=_TagLookup({"doc-1"}),
    )
    try:
        with pytest.raises(DataAnalysisAccessError):
            session.load_csv("doc-1")
        assert files.open_count == 0
    finally:
        session.cleanup()


def test_cleanup_closes_session_and_is_idempotent() -> None:
    session = DataAnalysisSession(_Knowledge(_record()), lambda _: _Files(b"x\n1\n"))
    session.load_csv("doc-1")
    session.cleanup()
    session.cleanup()
    with pytest.raises(RuntimeError, match="session is closed"):
        session.load_csv("doc-1")


def test_rejects_non_select_and_missing_document() -> None:
    session = DataAnalysisSession(_Knowledge(_record()), lambda _: _Files(b"x\n1\n"))
    try:
        with pytest.raises(LookupError, match="not found"):
            session.load_csv("missing")
        with pytest.raises(ValueError, match="only SELECT"):
            session.query("doc-1", "DELETE FROM dataset")
    finally:
        session.cleanup()
