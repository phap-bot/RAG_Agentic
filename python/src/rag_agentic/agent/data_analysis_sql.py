"""Read-only SQL boundary for the agent's document analysis tool.

Ported from ``internal/agent/tools/data_analysis.go`` and
``internal/utils/inject.go``; see the repository LICENSE for source
attribution and terms.
"""

from __future__ import annotations

import duckdb
from sqlglot import exp, parse
from sqlglot.errors import ParseError


DATA_ANALYSIS_TABLE_NAME = "dataset"
_DANGEROUS_PREFIXES = ("pg_", "lo_", "dblink", "file_", "copy_", "binary_")
_DANGEROUS_FUNCTIONS = frozenset(
    {
        "current_setting",
        "set_config",
        "query_to_xml",
        "xpath",
        "xmlparse",
        "xmlroot",
        "xmlelement",
        "xmlforest",
        "xmlconcat",
        "xmlagg",
        "xmlpi",
        "xmlcomment",
        "xmlexists",
        "xml_is_well_formed",
        "xpath_exists",
        "table_to_xml",
        "cursor_to_xml",
        "database_to_xml",
        "schema_to_xml",
        "txid_current",
        "txid_current_snapshot",
        "txid_snapshot_xmin",
        "txid_snapshot_xmax",
        "encode",
        "decode",
        "create_extension",
        "copy",
        "copy_to",
        "copy_from",
        "pg_copy_to",
        "pg_dump",
        "pg_dumpall",
        "pg_restore",
        "pg_basebackup",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_rotate_logfile",
        "pg_advisory_lock",
        "pg_advisory_unlock",
        "pg_advisory_lock_shared",
        "pg_advisory_unlock_shared",
        "pg_try_advisory_lock",
        "pg_try_advisory_lock_shared",
        "pg_start_backup",
        "pg_stop_backup",
        "pg_switch_wal",
        "pg_create_restore_point",
        "postgres_fdw_handler",
        "file_fdw_handler",
        "plpgsql_call_handler",
        "plpython_call_handler",
        "plperl_call_handler",
        "pg_catalog",
        "information_schema",
        "read_text",
        "read_blob",
        "read_csv",
        "read_csv_auto",
        "read_parquet",
        "read_json",
        "read_json_auto",
        "read_ndjson",
        "read_ndjson_auto",
        "read_json_objects",
        "read_xlsx",
        "sniff_csv",
        "glob",
        "st_read",
        "st_read_meta",
    }
)


class DataAnalysisSQLValidationError(ValueError):
    """The query violates the document-only, read-only analysis contract."""


def validate_data_analysis_sql(
    sql: str,
    *,
    physical_table: str = "",
) -> None:
    """Validate one SELECT against the selected document's table only.

    Subqueries are permitted, matching Go's data analysis policy, but every
    table and function in the complete AST is checked. Table-valued functions,
    CTEs, set operations, mutations, and multiple statements are rejected.
    """
    try:
        duckdb_statements = duckdb.extract_statements(sql)
    except duckdb.Error as exc:
        raise DataAnalysisSQLValidationError(f"SQL parse error: {exc}") from exc
    if len(duckdb_statements) != 1:
        raise DataAnalysisSQLValidationError("query must contain exactly one statement")
    if duckdb_statements[0].type.name != "SELECT":
        raise DataAnalysisSQLValidationError("only SELECT queries are allowed")

    try:
        statements = parse(sql, read="duckdb")
    except ParseError as exc:
        raise DataAnalysisSQLValidationError(f"SQL parse error: {exc}") from exc

    if len(statements) != 1 or statements[0] is None:
        raise DataAnalysisSQLValidationError("query must contain exactly one statement")
    statement = statements[0]
    if not isinstance(statement, exp.Select):
        raise DataAnalysisSQLValidationError("only SELECT queries are allowed")

    if any(statement.find_all(exp.With)):
        raise DataAnalysisSQLValidationError("WITH clauses (CTEs) are not allowed")
    if any(statement.find_all((exp.Union, exp.Intersect, exp.Except))):
        raise DataAnalysisSQLValidationError("compound queries are not allowed")
    if any(statement.find_all(exp.Into)):
        raise DataAnalysisSQLValidationError("SELECT INTO is not allowed")
    if any(statement.find_all(exp.Lock)):
        raise DataAnalysisSQLValidationError("locking clauses are not allowed")

    for select in (statement, *statement.find_all(exp.Select)):
        _reject_table_functions_in_from(select)
    _validate_tables(statement, physical_table)
    _validate_functions(statement)


def _reject_table_functions_in_from(statement: exp.Select) -> None:
    from_clause = statement.args.get("from_")
    sources: list[exp.Expression] = []
    if from_clause is not None and from_clause.this is not None:
        sources.append(from_clause.this)
    for join in statement.args.get("joins") or ():
        if join.this is not None:
            sources.append(join.this)

    for source in sources:
        if isinstance(source, exp.Table):
            if not isinstance(source.this, exp.Identifier):
                raise DataAnalysisSQLValidationError(
                    "functions in FROM clauses are not allowed"
                )
            if source.args.get("sample") is not None:
                raise DataAnalysisSQLValidationError("unsupported FROM item")
        elif not isinstance(source, exp.Subquery):
            raise DataAnalysisSQLValidationError(
                "functions in FROM clauses are not allowed"
            )


def _validate_tables(statement: exp.Select, physical_table: str) -> None:
    allowed = {DATA_ANALYSIS_TABLE_NAME.casefold()}
    if physical_table:
        allowed.add(physical_table.casefold())
    tables = list(statement.find_all(exp.Table))
    if not tables:
        raise DataAnalysisSQLValidationError("query must reference the selected document")

    for table in tables:
        identifier = table.this
        if not isinstance(identifier, exp.Identifier):
            raise DataAnalysisSQLValidationError(
                "functions in FROM clauses are not allowed"
            )
        name = identifier.name if identifier.args.get("quoted") else identifier.name.lower()
        qualified = bool(table.catalog) or (bool(table.db) and table.db.casefold() != "public")
        if qualified or name.casefold() not in allowed:
            raise DataAnalysisSQLValidationError(
                f"table {name!r} is not allowed; the selected document is exposed "
                f"as the single table {DATA_ANALYSIS_TABLE_NAME!r}; write the query "
                "against that table and pass the document only through knowledge_id"
            )


def _validate_functions(statement: exp.Select) -> None:
    for function in statement.find_all(exp.Func):
        name = _function_name(function)
        if name in _DANGEROUS_FUNCTIONS or name.startswith(_DANGEROUS_PREFIXES):
            raise DataAnalysisSQLValidationError(f"function {name!r} is not allowed")


def _function_name(function: exp.Func) -> str:
    name = function.name or function.sql_name()
    return name.casefold().rsplit(".", 1)[-1]


__all__ = [
    "DATA_ANALYSIS_TABLE_NAME",
    "DataAnalysisSQLValidationError",
    "validate_data_analysis_sql",
]
