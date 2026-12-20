"""Session-scoped CSV analysis backed by DuckDB.

Ports CSV and Excel document loading from Go's ``DataAnalysisTool``. Storage
and authorization remain injected boundaries so deployments can bind their
tenant-aware repositories and provider-specific file services without exposing
them to SQL.
"""

from __future__ import annotations

import json
import math
import tempfile
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event, RLock, Thread
from typing import Any, BinaryIO, Protocol
from uuid import uuid4
from xml.etree import ElementTree as ET

import duckdb
from python_calamine import CalamineWorkbook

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
        return self.load_document(knowledge_id, cancellation_event)

    def load_document(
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
            if file_type not in {"csv", "xlsx", "xls"}:
                raise ValueError(
                    f"unsupported file type: {file_type} "
                    "(supported types: csv, xlsx, xls)"
                )

            table = self._table_name(knowledge_id)
            if table not in self._loaded_tables:
                if file_type == "csv":
                    self._create_csv_table(table, knowledge, cancellation_event)
                else:
                    self._create_excel_table(table, knowledge, cancellation_event)
            return self._read_schema(table)

    def query(
        self,
        knowledge_id: str,
        sql: str,
        cancellation_event: Event | None = None,
    ) -> list[dict[str, str]]:
        schema = self.load_document(knowledge_id, cancellation_event)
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

    def _create_excel_table(
        self,
        table: str,
        knowledge: Mapping[str, Any],
        cancellation_event: Event | None,
    ) -> None:
        reference = str(knowledge.get("file_path") or "")
        file_type = str(knowledge.get("file_type") or "xlsx").strip().casefold()
        if not reference:
            raise ValueError("knowledge file_path is required")
        if cancellation_event is not None and cancellation_event.is_set():
            raise InterruptedError("data analysis cancelled")

        with tempfile.TemporaryDirectory(prefix="rag-agentic-analysis-") as temp_dir:
            local_path = Path(temp_dir) / f"source.{file_type}"
            source = self._file_service_for(knowledge).get_file(reference)
            try:
                with local_path.open("wb") as destination:
                    _copy_cancellable(source, destination, cancellation_event)
            finally:
                source.close()

            try:
                workbook = CalamineWorkbook.from_path(local_path)
            except Exception as exc:
                if file_type == "xls":
                    raise ValueError(
                        "legacy binary .xls workbooks could not be read; re-save the "
                        "workbook as .xlsx or export the sheet as .csv"
                    ) from exc
                raise ValueError(f"failed to open Excel workbook: {exc}") from exc

            loaded_sheets: list[tuple[str, list[str], list[list[str | None]]]] = []
            try:
                merged_ranges = (
                    _excel_merged_ranges(local_path) if file_type == "xlsx" else {}
                )
                for sheet_name in workbook.sheet_names:
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise InterruptedError("data analysis cancelled")
                    sheet = workbook.get_sheet_by_name(sheet_name)
                    rows = sheet.to_python(skip_empty_area=False)
                    if not any(_row_has_value(row) for row in rows):
                        continue
                    header_index, trim_at_blank = _detect_excel_header_row(
                        rows, merged_ranges.get(sheet_name, ())
                    )
                    if header_index is None:
                        continue
                    data_rows: list[list[str | None]] = []
                    for row in rows[header_index + 1 :]:
                        if not _row_has_value(row):
                            if trim_at_blank:
                                break
                            continue
                        values = [_excel_cell_text(value) for value in row]
                        data_rows.append(values)
                    header = _excel_column_names(rows[header_index], data_rows)
                    if not header:
                        continue
                    data_rows = [row[: len(header)] for row in data_rows]
                    loaded_sheets.append((sheet_name, header, data_rows))
            finally:
                workbook.close()

            if not loaded_sheets:
                raise ValueError("excel workbook contains no non-empty worksheets")

            columns: list[str] = []
            column_by_key: dict[str, str] = {}
            for _, header, _ in loaded_sheets:
                for name in header:
                    key = name.casefold()
                    if key not in column_by_key:
                        column_by_key[key] = name
                        columns.append(name)
            sheet_name_column = "__sheet_name"
            suffix = 1
            while sheet_name_column.casefold() in column_by_key:
                sheet_name_column = f"__sheet_name_{suffix}"
                suffix += 1
            column_by_key[sheet_name_column.casefold()] = sheet_name_column
            columns.append(sheet_name_column)
            self._created_tables.append(table)
            quoted_columns = ", ".join(
                f"{_quote_identifier(name)} VARCHAR" for name in columns
            )
            self._db.execute(f'CREATE TABLE "{table}" ({quoted_columns})')
            quoted_table_columns = ", ".join(
                _quote_identifier(name) for name in columns
            )
            placeholders = ", ".join("?" for _ in columns)
            insert_sql = f'INSERT INTO "{table}" ({quoted_table_columns}) VALUES ({placeholders})'
            rows_to_insert: list[tuple[str | None, ...]] = []
            for sheet_name, header, data_rows in loaded_sheets:
                for row in data_rows:
                    values_by_name = {
                        column_by_key[name.casefold()]: (
                            row[index] if index < len(row) else None
                        )
                        for index, name in enumerate(header)
                    }
                    values_by_name[sheet_name_column] = sheet_name
                    rows_to_insert.append(
                        tuple(values_by_name.get(name) for name in columns)
                    )
            if rows_to_insert:
                self._db.executemany(insert_sql, rows_to_insert)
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


_CURRENCY_PREFIXES = "$¥€£"


def _row_has_value(row: Sequence[Any]) -> bool:
    return any(value is not None and str(value) != "" for value in row)


def _detect_excel_header_row(
    rows: Sequence[Sequence[Any]],
    merges: Sequence[tuple[int, int, int, int]] = (),
) -> tuple[int | None, bool]:
    """Mirror Go's merge-aware Excel preamble/header decision."""
    nonempty = [index for index, row in enumerate(rows) if _row_has_value(row)][:30]
    if not nonempty:
        return None, False
    probes = [(index + 1, _excel_probe_cells(rows[index])) for index in nonempty]
    if len(probes) < 2 or max((len(cells) for _, cells in probes[1:]), default=0) < 2:
        return nonempty[0], False
    h = 0
    merged_banner = False
    limit = min(len(probes) - 1, 10)
    while h < limit:
        row_num, cells = probes[h]
        if len(cells) == 1:
            if _row_has_non_banner_vertical_merge(row_num, 1, merges):
                break
            next_banner = merged_banner or _row_has_horizontal_banner_merge(
                row_num, cells[0][0], merges
            )
            if not _has_header_target_after_single(
                probes, h, limit, merges, next_banner
            ):
                break
            merged_banner = next_banner
            h += 1
        elif len(cells) == 2:
            if h + 1 >= len(probes) or not _is_sparse_excel_metadata(
                row_num, cells, probes[h + 1][1], merges, h > 0
            ):
                break
            h += 1
        else:
            break
    _, header_cells = probes[h]
    if (
        h == 0
        or len(header_cells) < 2
        or not (
            merged_banner or _is_text_header_row([value for _, value in header_cells])
        )
    ):
        return nonempty[0], False
    return nonempty[h], True


def _is_text_header_row(row: Sequence[Any]) -> bool:
    values = [value for value in row if value is not None and str(value) != ""]
    return bool(values) and sum(
        not _is_numeric_header(value) for value in values
    ) * 2 > len(values)


def _excel_probe_cells(row: Sequence[Any]) -> list[tuple[int, Any]]:
    return [
        (i + 1, value)
        for i, value in enumerate(row)
        if value is not None and str(value) != ""
    ]


def _has_header_target_after_single(probes, idx, limit, merges, merged_banner) -> bool:
    for target in range(idx + 1, min(limit, len(probes) - 1) + 1):
        row_num, cells = probes[target]
        if len(cells) == 1:
            if _row_has_non_banner_vertical_merge(row_num, 1, merges):
                return False
            merged_banner |= _row_has_horizontal_banner_merge(
                row_num, cells[0][0], merges
            )
            continue
        if (
            len(cells) == 2
            and target + 1 <= limit
            and _is_sparse_excel_metadata(
                row_num, cells, probes[target + 1][1], merges, True
            )
        ):
            return True
        return len(cells) >= 2 and (
            merged_banner or _is_text_header_row([v for _, v in cells])
        )
    return False


def _is_sparse_excel_metadata(row_num, cells, next_cells, merges, prev_banner) -> bool:
    if (
        len(cells) != 2
        or len(next_cells) < 4
        or not _is_text_header_row([v for _, v in next_cells])
    ):
        return False
    if (
        _row_has_non_banner_vertical_merge(row_num, 2, merges)
        or _row_covered_columns(row_num, cells, merges) > 2
    ):
        return False
    span = max(col for col, _ in cells) - min(col for col, _ in cells) + 1
    return prev_banner or span > len(cells)


def _row_has_horizontal_banner_merge(row_num, col, merges) -> bool:
    return any(
        r1 <= row_num <= r2 and c1 <= col <= c2 and c2 > c1 for c1, r1, c2, r2 in merges
    )


def _row_has_non_banner_vertical_merge(row_num, cell_count, merges) -> bool:
    return any(
        r1 == row_num and r2 > row_num and not (cell_count == 1 and c2 > c1)
        for c1, r1, c2, r2 in merges
    )


def _row_covered_columns(row_num, cells, merges) -> int:
    covered = {col for col, _ in cells}
    for col, _ in cells:
        for c1, r1, c2, r2 in merges:
            if r1 <= row_num <= r2 and c1 <= col <= c2:
                covered.update(range(c1, c2 + 1))
    return len(covered)


def _excel_merged_ranges(path: Path):
    """Read merged-cell refs through workbook relationships (XLSX only)."""
    ns = {
        "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "p": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    result = {}
    with zipfile.ZipFile(path) as archive:
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels.findall("p:Relationship", ns)
        }
        for sheet in workbook.findall("m:sheets/m:sheet", ns):
            name = sheet.attrib.get("name", "")
            target = targets.get(sheet.attrib.get(f"{{{ns['r']}}}id", ""))
            if not name or not target:
                continue
            part = target.lstrip("/") if target.startswith("/") else f"xl/{target}"
            parts = []
            for segment in part.split("/"):
                if segment == "..":
                    if parts:
                        parts.pop()
                elif segment not in {"", "."}:
                    parts.append(segment)
            part = "/".join(parts)
            try:
                root = ET.fromstring(archive.read(part))
            except KeyError:
                continue
            result[name] = [
                bounds
                for item in root.findall("m:mergeCells/m:mergeCell", ns)
                if (bounds := _parse_excel_range(item.attrib.get("ref", "")))
                is not None
            ]
    return result


def _parse_excel_range(ref: str):
    try:
        first, last = ref.split(":", 1)
        return (*_parse_excel_cell(first), *_parse_excel_cell(last))
    except (ValueError, IndexError):
        return None


def _parse_excel_cell(cell: str):
    letters = "".join(char for char in cell if char.isalpha()).upper()
    digits = "".join(char for char in cell if char.isdigit())
    col = 0
    for char in letters:
        col = col * 26 + ord(char) - 64
    return col, int(digits)


def _is_numeric_header(value: Any) -> bool:
    cleaned = str(value).strip().lstrip(_CURRENCY_PREFIXES).removesuffix("%")
    cleaned = cleaned.replace(",", "").strip()
    if not cleaned:
        return False
    try:
        number = float(cleaned)
    except ValueError:
        return False
    return math.isfinite(number)


def _excel_column_names(
    header: Sequence[Any], data_rows: Sequence[Sequence[str | None]]
) -> list[str]:
    used_width = max(
        (
            index + 1
            for row in (header, *data_rows)
            for index, value in enumerate(row)
            if value is not None and str(value) != ""
        ),
        default=0,
    )
    names: list[str] = []
    seen: dict[str, int] = {}
    for index in range(used_width):
        value = header[index] if index < len(header) else None
        base = _excel_cell_text(value)
        if base is None or not base.strip():
            base = f"C{index}"
        occurrence = seen.get(base.casefold(), 0)
        seen[base.casefold()] = occurrence + 1
        names.append(base if occurrence == 0 else f"{base}_{occurrence}")
    return names


def _excel_cell_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return str(int(value))
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


__all__ = [
    "AnalysisColumn",
    "AnalysisFileServiceResolver",
    "AnalysisSchema",
    "DataAnalysisAccessError",
    "DataAnalysisSession",
    "KnowledgeRepository",
    "KnowledgeTagLookup",
]
