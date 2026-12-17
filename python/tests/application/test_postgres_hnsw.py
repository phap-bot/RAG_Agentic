from contextlib import contextmanager
from threading import Event

import pytest

from rag_agentic.application.postgres_hnsw import (
    MAX_HNSW_HALFVEC_DIMENSION,
    PostgresHNSWIndexManager,
)


class Result:
    def __init__(self, *, scalar=None, rows=()):
        self._scalar = scalar
        self._rows = list(rows)

    def scalar_one(self):
        return self._scalar

    def scalar_one_or_none(self):
        return self._scalar

    def mappings(self):
        return self

    def all(self):
        return self._rows


class IdentifierPreparer:
    @staticmethod
    def quote_schema(name):
        return f'"{name}"'

    @staticmethod
    def quote(name):
        return f'"{name}"'


class Dialect:
    identifier_preparer = IdentifierPreparer()


class FakeConnection:
    dialect = Dialect()

    def __init__(self, *, locked=True, indexes=(), in_flight=0, verified=True):
        self.locked = locked
        self.indexes = list(indexes)
        self.in_flight = in_flight
        self.verified = verified
        self.calls = []
        self.isolation_level = None
        self.catalog_error = None

    def execution_options(self, **kwargs):
        self.isolation_level = kwargs.get("isolation_level")
        return self

    def execute(self, statement, parameters=None):
        sql = str(statement)
        self.calls.append((sql, parameters))
        if "pg_try_advisory_lock" in sql:
            return Result(scalar=self.locked)
        if "FROM pg_index AS i" in sql:
            if self.catalog_error:
                raise self.catalog_error
            return Result(rows=self.indexes)
        if "pg_stat_progress_create_index" in sql:
            return Result(scalar=self.in_flight)
        if "WHERE indexrelid = to_regclass" in sql:
            return Result(scalar=self.verified)
        return Result()


class FakeEngine:
    def __init__(self, connection):
        self.connection = connection
        self.connect_count = 0

    @contextmanager
    def connect(self):
        self.connect_count += 1
        yield self.connection


def sql_calls(connection, pattern):
    return [sql for sql, _ in connection.calls if pattern in sql]


def test_ensure_index_schedules_dimension_once_and_respects_auto_migrate(monkeypatch):
    completed = Event()

    class RecordingManager(PostgresHNSWIndexManager):
        def create_index(self, dimension):
            completed.set()

    manager = RecordingManager(FakeEngine(FakeConnection()), auto_index=True)
    manager.ensure_index(768)
    manager.ensure_index(768)
    assert completed.wait(1)

    disabled = RecordingManager(FakeEngine(FakeConnection()), auto_index=False)
    disabled.ensure_index(768)
    assert disabled._seen_dimensions == set()

    monkeypatch.setenv("AUTO_MIGRATE", "false")
    env_disabled = PostgresHNSWIndexManager(FakeEngine(FakeConnection()))
    env_disabled.ensure_index(768)
    assert env_disabled._seen_dimensions == set()


def test_valid_existing_index_only_takes_and_releases_advisory_lock():
    connection = FakeConnection(
        indexes=[
            {"schema_name": "public", "index_name": "custom_hnsw", "valid": True}
        ]
    )
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    assert connection.isolation_level == "AUTOCOMMIT"
    assert len(sql_calls(connection, "pg_try_advisory_lock")) == 1
    assert len(sql_calls(connection, "pg_advisory_unlock")) == 1
    assert not sql_calls(connection, "CREATE INDEX")
    assert not sql_calls(connection, "SET statement_timeout")


def test_busy_advisory_lock_skips_catalog_and_ddl():
    connection = FakeConnection(locked=False)
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    assert not sql_calls(connection, "FROM pg_index AS i")
    assert not sql_calls(connection, "pg_advisory_unlock")
    assert not sql_calls(connection, "CREATE INDEX")


def test_missing_index_is_created_concurrently_verified_and_timeout_is_reset():
    connection = FakeConnection()
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    ddl = sql_calls(connection, "CREATE INDEX CONCURRENTLY")
    assert len(ddl) == 1
    assert "embeddings_embedding_idx_768" in ddl[0]
    assert "halfvec(768)" in ddl[0]
    assert "WHERE (dimension = 768)" in ddl[0]
    assert len(sql_calls(connection, "WHERE indexrelid = to_regclass")) == 1
    assert len(sql_calls(connection, "SET statement_timeout = 0")) == 1
    assert len(sql_calls(connection, "RESET statement_timeout")) == 1
    assert len(sql_calls(connection, "pg_advisory_unlock")) == 1


def test_invalid_owned_index_is_dropped_concurrently_before_rebuild():
    connection = FakeConnection(
        indexes=[
            {
                "schema_name": "public",
                "index_name": "embeddings_embedding_idx_768",
                "valid": False,
            }
        ]
    )
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    drop = sql_calls(connection, "DROP INDEX CONCURRENTLY")
    assert drop == [
        'DROP INDEX CONCURRENTLY IF EXISTS "public"."embeddings_embedding_idx_768"'
    ]
    assert len(sql_calls(connection, "CREATE INDEX CONCURRENTLY")) == 1


def test_invalid_index_still_building_is_left_alone():
    connection = FakeConnection(
        indexes=[
            {
                "schema_name": "public",
                "index_name": "embeddings_embedding_idx_768",
                "valid": False,
            }
        ],
        in_flight=1,
    )
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    assert not sql_calls(connection, "DROP INDEX CONCURRENTLY")
    assert not sql_calls(connection, "CREATE INDEX CONCURRENTLY")
    assert len(sql_calls(connection, "RESET statement_timeout")) == 1
    assert len(sql_calls(connection, "pg_advisory_unlock")) == 1


def test_invalid_operator_index_is_preserved_while_owned_index_is_created():
    connection = FakeConnection(
        indexes=[
            {"schema_name": "tenant schema", "index_name": "operator index", "valid": False}
        ]
    )
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    manager.create_index(768)

    assert not sql_calls(connection, "DROP INDEX CONCURRENTLY")
    assert len(sql_calls(connection, "CREATE INDEX CONCURRENTLY")) == 1


def test_halfvec_dimension_limit_skips_database_connection():
    engine = FakeEngine(FakeConnection())
    manager = PostgresHNSWIndexManager(engine)

    manager.create_index(MAX_HNSW_HALFVEC_DIMENSION + 1)

    assert engine.connect_count == 0


def test_failed_index_verification_still_resets_timeout_and_unlocks():
    connection = FakeConnection(verified=False)
    manager = PostgresHNSWIndexManager(FakeEngine(connection))

    with pytest.raises(RuntimeError, match="missing or invalid"):
        manager.create_index(768)

    assert len(sql_calls(connection, "RESET statement_timeout")) == 1
    assert len(sql_calls(connection, "pg_advisory_unlock")) == 1
