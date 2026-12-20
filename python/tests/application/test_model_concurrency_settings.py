from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
import pytest

from rag_agentic.application.model_concurrency_settings import (
    DEFAULT_MODEL_MAX_CONCURRENCY,
    MODEL_MAX_CONCURRENCY_KEY,
    ModelConcurrencySettings,
    SystemSettingResolver,
)
from rag_agentic.application.repository.system_setting import (
    SQLSystemSettingRepository,
    metadata,
)


def make_repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, SQLSystemSettingRepository(sessionmaker(bind=engine))


def test_system_setting_repository_reads_orders_upserts_and_deletes():
    engine, repository = make_repository()
    try:
        repository.upsert(
            {
                "key": "z.setting",
                "value": "last",
                "value_type": "string",
                "category": "worker",
            }
        )
        repository.upsert(
            {
                "key": MODEL_MAX_CONCURRENCY_KEY,
                "value": 16,
                "value_type": "int",
                "category": "worker",
            }
        )
        first = repository.get(MODEL_MAX_CONCURRENCY_KEY)
        assert first is not None
        original_id = first["id"]
        original_created = first["created_at"]

        repository.upsert(
            {
                "key": MODEL_MAX_CONCURRENCY_KEY,
                "value": 24,
                "value_type": "int",
                "category": "limits",
                "last_modified_by": "admin-1",
            }
        )
        updated = repository.get(MODEL_MAX_CONCURRENCY_KEY)
        assert updated["id"] == original_id
        assert updated["created_at"] == original_created
        assert updated["value"] == 24
        assert updated["last_modified_by"] == "admin-1"
        assert [row["key"] for row in repository.list()] == [
            MODEL_MAX_CONCURRENCY_KEY,
            "z.setting",
        ]
        assert repository.delete(MODEL_MAX_CONCURRENCY_KEY) is True
        assert repository.delete(MODEL_MAX_CONCURRENCY_KEY) is False
        assert repository.get(MODEL_MAX_CONCURRENCY_KEY) is None
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("stored", "actor", "env", "expected"),
    [
        (40, "admin-1", "8", 40),
        (DEFAULT_MODEL_MAX_CONCURRENCY, "", "8", 8),
        (DEFAULT_MODEL_MAX_CONCURRENCY, "admin-1", "8", 32),
        ("41", "admin-1", "8", 41),
        ("invalid", "admin-1", "8", 8),
        (None, "", "0", 0),
        (None, "", "invalid", 32),
    ],
)
def test_model_concurrency_setting_resolves_db_env_and_default(
    stored, actor, env, expected
):
    class Repository:
        def get(self, _key):
            if stored is None:
                return None
            return {"value": stored, "last_modified_by": actor}

    setting = ModelConcurrencySettings(
        Repository(), environ={"WEKNORA_MODEL_MAX_CONCURRENCY": env}
    )
    assert setting.get_int() == expected


def test_model_concurrency_setting_db_failure_falls_back_to_environment():
    class BrokenRepository:
        def get(self, _key):
            raise ConnectionError("database unavailable")

    setting = ModelConcurrencySettings(
        BrokenRepository(), environ={"WEKNORA_MODEL_MAX_CONCURRENCY": "7"}
    )
    assert setting.get_int() == 7


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [(0, 0), (-3, -3), (7.0, 7), ("12", 12)],
)
def test_model_concurrency_update_persists_and_applies_live_limit(raw_value, expected):
    class Repository:
        row = None

        def upsert(self, row):
            self.row = dict(row)

        def get(self, _key):
            return self.row

        def delete(self, _key):
            self.row = None
            return True

    repository = Repository()
    applied = []
    setting = ModelConcurrencySettings(repository, apply_limit=applied.append)

    row = setting.update(raw_value, actor_id="admin-1")

    assert row["value"] == expected
    assert row["value_type"] == "int"
    assert row["last_modified_by"] == "admin-1"
    assert applied == [expected]


@pytest.mark.parametrize("raw_value", [True, 1.5, "1.5", 1 << 63, -(1 << 63) - 1])
def test_model_concurrency_update_rejects_non_integer_or_out_of_range_values(raw_value):
    class Repository:
        def upsert(self, _row):
            raise AssertionError("invalid values must not be persisted")

        def get(self, _key):
            return None

    setting = ModelConcurrencySettings(Repository())
    with pytest.raises(ValueError, match="integer"):
        setting.update(raw_value)


def test_model_concurrency_setting_initialize_and_reset_apply_fallback():
    class Repository:
        row = {"value": 5, "last_modified_by": "admin-1"}

        def get(self, _key):
            return self.row

        def delete(self, _key):
            self.row = None
            return True

    repository = Repository()
    applied = []
    setting = ModelConcurrencySettings(
        repository,
        environ={"WEKNORA_MODEL_MAX_CONCURRENCY": "9"},
        apply_limit=applied.append,
    )

    assert setting.initialize() == 5
    assert setting.reset() is True
    assert applied == [5, 9]


def test_model_concurrency_reset_without_row_is_idempotent():
    class Repository:
        def get(self, _key):
            return None

        def delete(self, _key):
            return False

    applied = []
    setting = ModelConcurrencySettings(Repository(), apply_limit=applied.append)
    assert setting.reset() is False
    assert applied == [DEFAULT_MODEL_MAX_CONCURRENCY]


def test_model_concurrency_update_readback_failure_returns_optimistic_row():
    class Repository:
        def upsert(self, _row):
            pass

        def get(self, _key):
            raise ConnectionError("readback unavailable")

    applied = []
    setting = ModelConcurrencySettings(Repository(), apply_limit=applied.append)
    row = setting.update(11)

    assert row["value"] == 11
    assert applied == [11]


@pytest.mark.parametrize(
    ("stored", "env", "default", "expected"),
    [
        ("stored", "environment", "default", "stored"),
        (None, "environment", "default", "environment"),
        (None, "", "default", "default"),
        (12, "environment", "default", "environment"),
    ],
)
def test_system_setting_resolver_string_precedence(stored, env, default, expected):
    class Repository:
        def get(self, _key):
            return None if stored is None else {"value": stored}

    resolver = SystemSettingResolver(Repository(), environ={"SETTING": env})
    assert resolver.get_string("sample.string", "SETTING", default) == expected


@pytest.mark.parametrize(
    ("stored", "env", "default", "expected"),
    [
        (True, "false", False, True),
        (None, "TRUE", False, True),
        (None, "T", False, True),
        (None, "0", True, False),
        (None, "yes", False, False),
        (None, " true ", False, False),
        ("true", "false", False, False),
    ],
)
def test_system_setting_resolver_bool_precedence(stored, env, default, expected):
    class Repository:
        def get(self, _key):
            return None if stored is None else {"value": stored}

    resolver = SystemSettingResolver(Repository(), environ={"SETTING": env})
    assert resolver.get_bool("sample.bool", "SETTING", default) is expected


@pytest.mark.parametrize(
    ("stored", "env", "default", "expected"),
    [
        (["db.example", "*.db.example"], "env.example", None, ["db.example", "*.db.example"]),
        (None, " one, , two ", ["fallback"], ["one", "two"]),
        (None, "", None, []),
        (None, "", ["fallback"], ["fallback"]),
        ([1, "bad"], "x, y", [], ["x", "y"]),
    ],
)
def test_system_setting_resolver_string_list_precedence(
    stored, env, default, expected
):
    class Repository:
        def get(self, _key):
            return None if stored is None else {"value": stored}

    resolver = SystemSettingResolver(Repository(), environ={"SETTING": env})
    assert resolver.get_string_list("sample.list", "SETTING", default) == expected


def test_system_setting_resolver_bootstrap_placeholder_only_applies_to_model_key():
    class Repository:
        def get(self, key):
            value = 32 if key == MODEL_MAX_CONCURRENCY_KEY else 7
            return {"value": value, "last_modified_by": ""}

    resolver = SystemSettingResolver(
        Repository(), environ={"MODEL_LIMIT": "9", "OTHER_LIMIT": "4"}
    )
    assert resolver.get_int(MODEL_MAX_CONCURRENCY_KEY, "MODEL_LIMIT", 32) == 9
    assert resolver.get_int("another.setting", "OTHER_LIMIT", 32) == 7
