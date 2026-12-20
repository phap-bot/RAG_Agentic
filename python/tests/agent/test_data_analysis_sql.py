import pytest

from rag_agentic.agent.data_analysis_sql import (
    DataAnalysisSQLValidationError,
    validate_data_analysis_sql,
)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) AS total FROM dataset",
        "SELECT d.name FROM dataset AS d WHERE d.name IS NOT NULL ORDER BY d.name",
        "SELECT * FROM public.dataset",
        "SELECT (SELECT COUNT(*) FROM dataset) AS total FROM dataset",
        "SELECT 'read_text(/etc/passwd)' AS note FROM dataset",
    ],
    ids=["aggregate", "filtered-alias", "public-schema", "subquery", "literal"],
)
def test_validate_data_analysis_sql_accepts_document_only_selects(query):
    validate_data_analysis_sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "UPDATE dataset SET name = 'changed'",
        "DELETE FROM dataset",
        "CREATE TABLE x AS SELECT * FROM dataset",
        "SELECT * INTO copy FROM dataset",
        "SELECT * FROM dataset FOR UPDATE",
        "WITH rows AS (SELECT * FROM dataset) SELECT * FROM rows",
        "SELECT * FROM dataset UNION SELECT * FROM dataset",
        "SELECT * FROM dataset; SELECT * FROM dataset",
        "SELECT * FROM another_table",
        "SELECT * FROM private.dataset",
        "SELECT read_text('/etc/passwd') FROM dataset",
        "SELECT read_csv_auto('/etc/passwd') FROM dataset",
        "SELECT * FROM read_csv_auto('/etc/passwd')",
        "SELECT * FROM dataset, UNNEST([1, 2]) AS item",
        "SELECT * FROM (SELECT * FROM read_parquet('/tmp/secret.parquet')) AS hidden",
        "SELECT pg_read_file('/etc/passwd') FROM dataset",
        "SELECT 1",
    ],
    ids=[
        "update",
        "delete",
        "create",
        "select-into",
        "locking",
        "cte",
        "union",
        "multiple-statements",
        "other-table",
        "other-schema",
        "read-text",
        "read-csv-function",
        "read-csv-table-function",
        "unnest-from",
        "nested-file-reader",
        "dangerous-prefix",
        "no-document-table",
    ],
)
def test_validate_data_analysis_sql_rejects_unsafe_or_out_of_scope_queries(query):
    with pytest.raises(DataAnalysisSQLValidationError):
        validate_data_analysis_sql(query)


def test_validate_data_analysis_sql_allows_internal_physical_table():
    validate_data_analysis_sql(
        'SELECT "name" FROM "data_analysis_123"',
        physical_table="data_analysis_123",
    )


def test_validate_data_analysis_sql_recommends_dataset_for_other_tables():
    with pytest.raises(DataAnalysisSQLValidationError, match="exposed as the single table 'dataset'"):
        validate_data_analysis_sql("SELECT * FROM customer_data")
