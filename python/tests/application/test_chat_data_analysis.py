import json

import pytest

from rag_agentic.application.chat_data_analysis import (
    ChatDataAnalysisPlugin,
    DataAnalysisFailure,
    run_data_analysis,
)
from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import EventManager
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.api import ChatResponse
from rag_agentic.models.rerank_passage import PassageSource


class Schema:
    def description(self):
        return "Table name: dataset\n- revenue (DOUBLE)\n"


class Session:
    def __init__(self, query_results=(), query_errors=()):
        self.query_results = list(query_results)
        self.query_errors = list(query_errors)
        self.loaded = []
        self.queries = []
        self.cleaned = False

    def load_document(self, knowledge_id, cancellation_event=None):
        self.loaded.append(knowledge_id)
        return Schema()

    def query(self, knowledge_id, sql, cancellation_event=None):
        self.queries.append((knowledge_id, sql))
        if self.query_errors:
            raise self.query_errors.pop(0)
        return self.query_results.pop(0)

    def cleanup(self):
        self.cleaned = True


class Model:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.messages = []

    def chat(self, messages, options, *, cancellation_event=None):
        self.messages.append((messages, options))
        return ChatResponse(content=self.responses.pop(0))


class ModelService:
    def __init__(self, model):
        self.model = model

    def get_chat_model(self, tenant_id, model_id):
        return self.model


class KnowledgeService:
    def get_knowledge_by_id(self, knowledge_id):
        return {"id": knowledge_id}


def hit(identifier, *, filename="data.csv", chunk_type="text"):
    return SearchHit(
        id=identifier,
        passage=PassageSource("retrieved passage"),
        score=0.5,
        knowledge_id=identifier,
        knowledge_title="Dataset",
        knowledge_filename=filename,
        chunk_type=chunk_type,
    )


def test_run_data_analysis_returns_none_when_model_says_not_needed():
    model = Model('{"needs_analysis": false, "sql": ""}')
    session = Session()
    assert run_data_analysis(model, session, "doc-1", "what is this", "schema") is None
    assert not session.queries
    assert model.messages[0][1].temperature == 0.1


def test_run_data_analysis_executes_sql_and_repairs_once():
    model = Model(
        '```json\n{"needs_analysis":true,"sql":"SELECT bad FROM dataset"}\n```',
        'Answer: {"needs_analysis":true,"sql":"SELECT revenue FROM dataset"}',
    )
    session = Session(
        query_results=[[{"revenue": "12"}]],
        query_errors=[ValueError("column bad not found")],
    )
    rows = run_data_analysis(model, session, "doc-1", "total revenue", "schema")
    assert rows == [{"revenue": "12"}]
    assert session.queries == [
        ("doc-1", "SELECT bad FROM dataset"),
        ("doc-1", "SELECT revenue FROM dataset"),
    ]
    assert len(model.messages) == 2
    assert "column bad not found" in model.messages[1][0][-1].content


def test_run_data_analysis_reports_second_execution_failure():
    model = Model(
        '{"needs_analysis":true,"sql":"SELECT bad FROM dataset"}',
        '{"needs_analysis":true,"sql":"SELECT still_bad FROM dataset"}',
    )
    session = Session(query_errors=[ValueError("first"), ValueError("second")])
    with pytest.raises(RuntimeError, match="second"):
        run_data_analysis(model, session, "doc", "sum", "schema")


def test_plugin_filters_table_chunks_and_appends_analysis_hit():
    model = Model('{"needs_analysis":true,"sql":"SELECT revenue FROM dataset"}')
    session = Session(query_results=[[{"revenue": "12"}]])
    manager = EventManager()
    ChatDataAnalysisPlugin(
        manager, ModelService(model), KnowledgeService(), lambda _: session
    )
    chat = ChatManage(
        tenant_id=4,
        chat_model_id="chat-model",
        query="revenue?",
        merge_result=[hit("doc-1"), hit("table", chunk_type="table_summary")],
    )
    assert manager.trigger(None, "data_analysis", chat) is None
    assert [result.id for result in chat.merge_result] == ["doc-1", "analysis_doc-1"]
    assert json.loads(chat.merge_result[-1].passage.content) == [{"revenue": "12"}]
    assert session.cleaned


def test_plugin_ignores_non_tabular_hits_and_continues():
    session = Session()
    chat = ChatManage(merge_result=[hit("doc", filename="notes.md")])
    called = []
    result = ChatDataAnalysisPlugin(None, ModelService(Model()), KnowledgeService(), lambda _: session).on_event(
        None, "data_analysis", chat, lambda: called.append(True)
    )
    assert result is None
    assert called == [True]
    assert chat.merge_result == [hit("doc", filename="notes.md")]
    assert not session.cleaned


def test_plugin_records_load_failure_and_continues():
    class BrokenSession(Session):
        def load_document(self, knowledge_id, cancellation_event=None):
            raise OSError("storage unavailable")

    session = BrokenSession()
    chat = ChatManage(query="total", merge_result=[hit("doc-1")])
    result = ChatDataAnalysisPlugin(None, ModelService(Model()), KnowledgeService(), lambda _: session).on_event(
        None, "data_analysis", chat, lambda: None
    )
    assert result is None
    assert chat.data_analysis_failure == DataAnalysisFailure(
        "data.csv", "failed to load tabular file for SQL analysis"
    )
    assert session.cleaned
