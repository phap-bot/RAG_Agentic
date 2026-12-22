"""Optional SQL analysis stage for retrieved CSV and Excel knowledge.

Ports ``PluginDataAnalysis`` from the Go chat pipeline. Tenant storage and
DuckDB session creation remain injected boundaries; planning, one repair retry,
chunk filtering, and result injection are owned here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
import logging
from typing import Any, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import DATA_ANALYSIS, EventType, NextPlugin, PluginError
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.api import Message, Options
from rag_agentic.models.chat_langfuse import llm_call_metadata
from rag_agentic.models.rerank_passage import PassageSource

logger = logging.getLogger(__name__)

_TABLE_CHUNK_TYPES = frozenset({"table_column", "table_summary"})
_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "needs_analysis": {"type": "boolean"},
        "sql": {"type": "string"},
    },
    "required": ["needs_analysis", "sql"],
    "additionalProperties": False,
}


@dataclass(frozen=True, slots=True)
class DataAnalysisFailure:
    file_name: str = ""
    reason: str = ""


class AnalysisSession(Protocol):
    def load_document(self, knowledge_id: str, cancellation_event=None) -> Any: ...
    def query(self, knowledge_id: str, sql: str, cancellation_event=None) -> list[dict[str, str]]: ...
    def cleanup(self) -> None: ...


class ChatDataAnalysisPlugin:
    """Analyze the first retrieved tabular file when its question needs SQL."""

    def __init__(
        self,
        event_manager: Any | None,
        model_service: Any,
        knowledge_service: Any,
        session_for: Callable[[ChatManage], AnalysisSession],
    ) -> None:
        self._model_service = model_service
        self._knowledge_service = knowledge_service
        self._session_for = session_for
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [DATA_ANALYSIS]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if not chat_manage.needs_retrieval():
            return next_plugin()

        data_files = [
            result for result in chat_manage.merge_result
            if _is_data_file(result.knowledge_filename)
        ]
        chat_manage.merge_result = [
            result for result in chat_manage.merge_result
            if result.chunk_type not in _TABLE_CHUNK_TYPES
        ]
        if not data_files:
            return next_plugin()

        target = data_files[0]
        try:
            knowledge = _get_knowledge(self._knowledge_service, target.knowledge_id)
        except Exception:
            logger.warning("data analysis knowledge lookup failed", exc_info=True)
            return next_plugin()
        if knowledge is None:
            return next_plugin()

        session: AnalysisSession | None = None
        try:
            session = self._session_for(chat_manage)
            schema = session.load_document(target.knowledge_id, chat_manage.cancellation_event)
        except Exception:
            logger.warning("data analysis table load failed knowledge_id=%s", target.knowledge_id, exc_info=True)
            chat_manage.data_analysis_failure = DataAnalysisFailure(
                target.knowledge_filename, "failed to load tabular file for SQL analysis"
            )
            if session is not None:
                session.cleanup()
            return next_plugin()

        try:
            model = self._model_service.get_chat_model(
                chat_manage.chat_model_context_tenant_id() or chat_manage.tenant_id,
                chat_manage.chat_model_id,
            )
            rows = run_data_analysis(
                model, session, target.knowledge_id, chat_manage.query,
                schema.description(), chat_manage.cancellation_event,
            )
        except Exception:
            logger.warning("data analysis planning/execution failed knowledge_id=%s", target.knowledge_id, exc_info=True)
            chat_manage.data_analysis_failure = DataAnalysisFailure(
                target.knowledge_filename, "SQL query planning or execution failed"
            )
            return next_plugin()
        finally:
            session.cleanup()

        if rows is not None:
            output = json.dumps(rows, ensure_ascii=False, indent=2)
            chat_manage.merge_result.append(
                SearchHit(
                    id="analysis_" + target.knowledge_id,
                    passage=PassageSource(output),
                    score=1.0,
                    match_type=9,
                    knowledge_id=target.knowledge_id,
                    knowledge_title=target.knowledge_title,
                    knowledge_filename=target.knowledge_filename,
                    knowledge_description=target.knowledge_description,
                    knowledge_custom_metadata=target.knowledge_custom_metadata,
                )
            )
        return next_plugin()


def run_data_analysis(
    model: Any,
    executor: AnalysisSession,
    knowledge_id: str,
    query: str,
    schema_description: str,
    cancellation_event=None,
) -> list[dict[str, str]] | None:
    """Ask for one read-only dataset query and retry once after SQL failure."""
    prompt = (
        f"User Question: {query}\n\nThe rows are exposed as the only table dataset.\n\n"
        f"Table Schema:\n{schema_description}\n"
        "Decide whether answering requires statistics, aggregation, or filtering. "
        'If yes, return one read-only DuckDB SELECT using only table "dataset". '
        'If no, return needs_analysis=false and an empty sql string.'
    )
    messages = [Message(role="user", content=prompt)]
    for attempt in range(2):
        with llm_call_metadata("data_analysis_plan", ""):
            response = model.chat(
                messages,
                Options(temperature=0.1, format={"type": "json_schema", "json_schema": {"name": "data_analysis_plan", "schema": _PLAN_SCHEMA, "strict": True}}),
                cancellation_event=cancellation_event,
            )
        plan = _parse_plan(response.content)
        sql = plan["sql"].strip()
        if not plan["needs_analysis"] or not sql:
            return None
        try:
            return executor.query(knowledge_id, sql, cancellation_event)
        except Exception as exc:
            if attempt:
                raise RuntimeError(f"SQL analysis failed after repair: {exc}") from exc
            messages.extend([
                Message(role="assistant", content=response.content),
                Message(
                    role="user",
                    content=(f"The SQL was rejected:\nSQL: {sql}\nError: {exc}\n\n"
                             'Fix it using only table dataset and exact schema column names. '
                             "Return needs_analysis=false if this cannot be answered."),
                ),
            ])
    raise RuntimeError("SQL analysis retry exhausted")


def _parse_plan(content: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    for index, char in enumerate(content):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(content[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping) and "needs_analysis" in value:
            needed = value["needs_analysis"]
            sql = value.get("sql", "")
            if isinstance(needed, bool) and isinstance(sql, str):
                return {"needs_analysis": needed, "sql": sql}
    raise ValueError("data analysis plan did not contain a valid JSON object")


def _is_data_file(filename: str) -> bool:
    return filename.casefold().endswith((".csv", ".xlsx", ".xls"))


def _get_knowledge(service: Any, knowledge_id: str) -> Any:
    lookup = getattr(service, "get_knowledge_by_id", None)
    if lookup is None:
        lookup = getattr(service, "get_knowledge_by_id_only")
    return lookup(knowledge_id)


__all__ = ["ChatDataAnalysisPlugin", "DataAnalysisFailure", "run_data_analysis"]
