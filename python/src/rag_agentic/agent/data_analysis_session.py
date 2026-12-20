"""Session-scoped CSV analysis backed by DuckDB.

Ports the CSV branch of Go's ``DataAnalysisTool``. Storage and authorization
remain injected boundaries so deployments can bind their tenant-aware
repositories and provider-specific file services without exposing them to SQL.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Any, BinaryIO, Protocol
from uuid import uuid4

import duckdb

from rag_agentic.agent.data_analysis_sql import validate_data_analysis_sql
from rag_agentic.application.knowledge_search import KnowledgeSearchTarget
from rag_agentic.application.text_encoding import new_reader


class KnowledgeRepository(Protocol):
    def get_knowledge_by_id_only(
        self, knowledge_id: str
    ) -> Mapping[str, Any] | None: ...


class AnalysisFileService(Protocol):
    def get_file(self, resource_ref: str) -> BinaryIO: ...


class AnalysisFileServiceResolver(Protocol):
    def __call__(self, knowledge: Mapping[str, Any]) -> AnalysisFileService: ...


class KnowledgeTagLookup(Protocol):
    def knowledge_ids_matching_tags(
        self, knowledge_id: str, tag_ids: Sequence[str]
    ) -> bool: ...


@dataclass(frozen=True, slots=True)
class AnalysisColumn:
    name: str
    type: str
    nullable: str


@dataclass(frozen=True, slots=True)
class AnalysisSchema:
    physical_table: str
    columns: tuple[AnalysisColumn, ...]
    row_count: int

    def description(self) -> str:
        lines = [
            "Table name: dataset",
            f"Columns: {len(self.columns)}",
            f"Rows: {self.row_count}",
            "",
            "Column info:",
        ]
        lines.extend(f"- {column.name} ({column.type})" for column in self.columns)
        return "\n".join(lines) + "\n"


class DataAnalysisAccessError(PermissionError):
    """The requested document is outside the current agent search scope."""


class DataAnalysisSession:
    """Own one DuckDB connection and the tables created during one agent turn."""

    def __init__(
        self,
        knowledge_repository: KnowledgeRepository,
        file_service_for: AnalysisFileServiceResolver,
        *,
        search_targets: Sequence[KnowledgeSearchTarget] | None = None,
        tag_lookup: KnowledgeTagLookup | None = None,
        session_id: str = "",
    ) -> None:
        self._knowledge = knowledge_repository
        self._file_service_for = file_service_for
        self._search_targets = (
            tuple(search_targets) if search_targets is not None else None
        )
        self._tag_lookup = tag_lookup
        self._session_id = session_id
        self._namespace = uuid4().hex
        self._db = duckdb.connect(":memory:")
        self._created_tables: list[str] = []
        self._loaded_tables: set[str] = set()
        self._lock = RLock()
        self._closed = False

    @property
    def session_id(self) -> str:
        return self._session_id

    def load_csv(
        self, knowledge_id: str, cancellation_event: Event | None = None
    ) -> AnalysisSchema:
        knowledge_id = knowledge_id.strip()
        if not knowledge_id:
            raise ValueError("knowledge_id is required")
        with self._lock:
            self._ensure_open()
            knowledge = self._knowledge.get_knowledge_by_id_only(knowledge_id)
            if knowledge is None:
                raise LookupError(f"document {knowledge_id} not found")
            self._authorize(knowledge_id, knowledge)
            file_type = str(knowledge.get("file_type") or "").strip().casefold()
            if file_type != "csv":
                raise ValueError(
                    f"unsupported file type: {file_type} (supported type: csv)"
                )

            table = self._table_name(knowledge_id)
            if table not in self._loaded_tables:
                self._create_csv_table(table, knowledge, cancellation_event)
            return self._read_schema(table)

    def query(
        self,
        knowledge_id: str,
        sql: str,
        cancellation_event: Event | None = None,
    ) -> list[dict[str, str]]:
        schema = self.load_csv(knowledge_id, cancellation_event)
        validate_data_analysis_sql(sql, physical_table=schema.physical_table)
        with self._lock:
            self._ensure_open()
            self._db.execute(
                f'CREATE OR REPLACE TEMP VIEW "dataset" AS SELECT * FROM "{schema.physical_table}"'
            )
            try:
                names, rows = self._execute_query(sql, cancellation_event)
                return [
                    {
                        name: _string_value(value)
                        for name, value in zip(names, row, strict=True)
                    }
                    for row in rows
                ]
            finally:
                self._db.execute('DROP VIEW IF EXISTS "dataset"')

    def _execute_query(
        self, sql: str, cancellation_event: Event | None
    ) -> tuple[list[str], list[tuple[Any, ...]]]:
        if cancellation_event is None:
            cursor = self._db.execute(sql)
            return [item[0] for item in cursor.description or ()], cursor.fetchall()
        if cancellation_event.is_set():
            raise InterruptedError("data analysis cancelled")

        stop_monitor = Event()

        def interrupt_query() -> None:
            while not stop_monitor.wait(0.05):
                if cancellation_event.is_set():
                    self._db.interrupt()
                    return

        monitor = Thread(
            target=interrupt_query, name="duckdb-cancellation", daemon=True
        )
        monitor.start()
        try:
            cursor = self._db.execute(sql)
            names = [item[0] for item in cursor.description or ()]
            rows = cursor.fetchall()
            if cancellation_event.is_set():
                raise InterruptedError("data analysis cancelled")
            return names, rows
        finally:
            stop_monitor.set()
            monitor.join(timeout=0.1)

    def cleanup(self) -> None:
        """Drop every table this session attempted to create, then close DuckDB."""
        with self._lock:
            if self._closed:
                return
            for table in self._created_tables:
                self._db.execute(f'DROP TABLE IF EXISTS "{table}"')
            self._created_tables.clear()
            self._loaded_tables.clear()
            self._db.close()
            self._closed = True

    def _authorize(self, knowledge_id: str, knowledge: Mapping[str, Any]) -> None:
        if self._search_targets is None:
            return
        kb_id = str(knowledge.get("knowledge_base_id") or "")
        tags: list[str] = []
        matched_kb = False
        for target in self._search_targets:
            if target.knowledge_base_id != kb_id:
                continue
            matched_kb = True
            target_tags = tuple(dict.fromkeys((*target.tag_ids, *target.scope_tag_ids)))
            allowed_ids = tuple(dict.fromkeys(target.knowledge_ids))
            if (
                target.target_type == "knowledge_base"
                and not allowed_ids
                and not target_tags
            ):
                return
            if knowledge_id in allowed_ids:
                return
            if not allowed_ids:
                tags.extend(target_tags)
        if (
            matched_kb
            and tags
            and self._tag_lookup is not None
            and self._tag_lookup.knowledge_ids_matching_tags(
                knowledge_id, tuple(dict.fromkeys(tags))
            )
        ):
            return
        raise DataAnalysisAccessError(
            f"document {knowledge_id} is not within the current Agent search scope"
        )

    def _create_csv_table(
        self,
        table: str,
        knowledge: Mapping[str, Any],
        cancellation_event: Event | None,
    ) -> None:
        reference = str(knowledge.get("file_path") or "")
        if not reference:
            raise ValueError("knowledge file_path is required")
        if cancellation_event is not None and cancellation_event.is_set():
            raise InterruptedError("data analysis cancelled")

        with tempfile.TemporaryDirectory(prefix="rag-agentic-analysis-") as temp_dir:
            source_path = Path(temp_dir) / "source.csv"
            normalized_path = Path(temp_dir) / "normalized.csv"
            source = self._file_service_for(knowledge).get_file(reference)
            try:
                with source_path.open("wb") as destination:
                    _copy_cancellable(source, destination, cancellation_event)
            finally:
                source.close()
            with source_path.open("rb") as source_file:
                reader, _ = new_reader(source_file, cancellation_event)
                with normalized_path.open("wb") as destination:
                    _copy_cancellable(reader, destination, cancellation_event)

            self._created_tables.append(table)
            path_literal = str(normalized_path).replace("'", "''")
            self._db.execute(
                f"CREATE TABLE \"{table}\" AS SELECT * FROM read_csv_auto('{path_literal}', header=true, all_varchar=true)"
            )
            self._loaded_tables.add(table)

    def _read_schema(self, table: str) -> AnalysisSchema:
        rows = self._db.execute(f'DESCRIBE "{table}"').fetchall()
        columns = tuple(
            AnalysisColumn(str(row[0]), str(row[1]), str(row[2])) for row in rows
        )
        count = int(self._db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])
        return AnalysisSchema(table, columns, count)

    def _table_name(self, knowledge_id: str) -> str:
        safe_id = "".join(char if char.isalnum() else "_" for char in knowledge_id)
        return f"k_{self._namespace}_{safe_id}"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("data analysis session is closed")


def _copy_cancellable(
    source: BinaryIO, destination: BinaryIO, cancellation_event: Event | None
) -> None:
    while True:
        if cancellation_event is not None and cancellation_event.is_set():
            raise InterruptedError("data analysis cancelled")
        chunk = source.read(64 * 1024)
        if not chunk:
            return
        destination.write(chunk)


def _string_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


__all__ = [
    "AnalysisColumn",
    "AnalysisFileServiceResolver",
    "AnalysisSchema",
    "DataAnalysisAccessError",
    "DataAnalysisSession",
    "KnowledgeRepository",
    "KnowledgeTagLookup",
]
