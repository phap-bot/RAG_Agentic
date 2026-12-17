from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert, select, text
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.model_service import ModelService
from rag_agentic.application.repository.model import (
    ModelRepositoryError,
    SQLModelRepository,
    metadata,
    models,
)


AES_KEY = "0123456789abcdef0123456789abcdef"


def make_repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, SQLModelRepository(sessionmaker(bind=engine))


def model_row(identifier, tenant_id, **extra):
    values = {
        "id": identifier,
        "tenant_id": tenant_id,
        "name": identifier,
        "display_name": "",
        "type": "Embedding",
        "source": "remote",
        "description": "",
        "parameters": {},
        "is_default": False,
        "is_builtin": False,
        "managed_by": "",
        "status": "active",
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "deleted_at": None,
    }
    return values | extra


def test_get_by_id_is_tenant_scoped_builtin_visible_and_soft_delete_aware():
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                [
                    model_row("own", 7),
                    model_row("other", 8),
                    model_row("builtin", 10000, is_builtin=True),
                    model_row(
                        "deleted",
                        7,
                        deleted_at=datetime(2026, 2, 1, tzinfo=timezone.utc),
                    ),
                    model_row("inactive", 7, status="download_failed"),
                ],
            )

        assert repository.get_by_id(7, "own")["tenant_id"] == 7
        assert repository.get_by_id(7, "other") is None
        assert repository.get_by_id(7, "builtin")["is_builtin"] is True
        assert repository.get_by_id(7, "deleted") is None
        assert repository.get_by_id(7, "inactive")["status"] == "download_failed"
    finally:
        engine.dispose()


def test_list_includes_builtin_rows_and_applies_optional_type_source_filters():
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                [
                    model_row("own-embed", 7),
                    model_row("own-chat", 7, type="KnowledgeQA"),
                    model_row("builtin-embed", 10000, is_builtin=True),
                    model_row("other-embed", 8),
                    model_row("deleted-embed", 7, deleted_at=datetime.now(timezone.utc)),
                ],
            )

        visible = repository.list_for_tenant(7)
        assert {row["id"] for row in visible} == {
            "own-embed",
            "own-chat",
            "builtin-embed",
        }
        filtered = repository.list(7, model_type="Embedding", source="remote")
        assert {row["id"] for row in filtered} == {"own-embed", "builtin-embed"}
    finally:
        engine.dispose()


def test_sql_repository_workspace_defaults_are_applied_by_model_service():
    engine, repository = make_repository()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE tenants "
                    "(id INTEGER PRIMARY KEY, default_settings TEXT)"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO tenants (id, default_settings) "
                    "VALUES (:tenant_id, :settings)"
                ),
                {
                    "tenant_id": 7,
                    "settings": '{"chat_model_id":"workspace-chat"}',
                },
            )
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                [
                    model_row("deployment-chat", 7, type="KnowledgeQA", is_default=True),
                    model_row("workspace-chat", 7, type="KnowledgeQA"),
                ],
            )

        assert repository.get_workspace_default_settings(7) == {
            "chat_model_id": "workspace-chat"
        }
        listed = ModelService(repository).list_models(7)

        by_id = {row["id"]: row for row in listed}
        assert by_id["workspace-chat"]["is_default"] is True
        assert by_id["workspace-chat"]["default_for"] == ["KnowledgeQA"]
        assert by_id["deployment-chat"]["is_default"] is False
        assert repository.get_by_id(7, "workspace-chat")["is_default"] is False
    finally:
        engine.dispose()


def test_workspace_defaults_return_none_for_missing_or_unconfigured_tenant():
    engine, repository = make_repository()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE tenants "
                    "(id INTEGER PRIMARY KEY, default_settings TEXT)"
                )
            )
            connection.execute(text("INSERT INTO tenants (id) VALUES (7)"))

        assert repository.get_workspace_default_settings(7) is None
        assert repository.get_workspace_default_settings(8) is None
    finally:
        engine.dispose()


def test_malformed_workspace_default_settings_raise_repository_error():
    engine, repository = make_repository()
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE tenants "
                    "(id INTEGER PRIMARY KEY, default_settings TEXT)"
                )
            )
            connection.execute(
                text("INSERT INTO tenants (id, default_settings) VALUES (7, '{bad')")
            )

        with pytest.raises(ModelRepositoryError, match="decode workspace default"):
            repository.get_workspace_default_settings(7)
    finally:
        engine.dispose()


def test_create_encrypts_secrets_and_read_decrypts_with_go_compatible_format(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        new_model = {
            "tenant_id": 7,
            "name": "text-embedding",
            "type": "Embedding",
            "source": "remote",
            "parameters": {"api_key": "secret-key", "app_secret": "app-secret"},
        }
        repository.create(new_model)

        with sessionmaker(bind=engine)() as session:
            stored = session.execute(select(models)).mappings().one()
        assert new_model["id"] == stored["id"]
        assert new_model["created_at"] is not None
        assert stored["parameters"]["api_key"].startswith("enc:v1:")
        assert stored["parameters"]["app_secret"].startswith("enc:v1:")
        read = repository.get_by_id(7, stored["id"])
        assert read["parameters"]["api_key"] == "secret-key"
        assert read["parameters"]["app_secret"] == "app-secret"
        assert read["status"] == "active"
    finally:
        engine.dispose()


@pytest.mark.parametrize("key", [None, "fedcba9876543210fedcba9876543210"])
def test_read_keeps_model_visible_and_blanks_credentials_when_decryption_fails(
    monkeypatch, key, caplog
):
    if key is None:
        monkeypatch.delenv("SYSTEM_AES_KEY", raising=False)
    else:
        monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
        repository.create(
            {
                "id": "protected",
                "tenant_id": 7,
                "name": "protected-model",
                "type": "Embedding",
                "source": "remote",
                "parameters": {"api_key": "api-secret"},
            }
        )
        if key is None:
            monkeypatch.delenv("SYSTEM_AES_KEY", raising=False)
        else:
            monkeypatch.setenv("SYSTEM_AES_KEY", key)

        row = repository.get_by_id(7, "protected")

        assert row["name"] == "protected-model"
        assert row["parameters"]["api_key"] == ""
        assert "decrypt failed" in caplog.text
    finally:
        engine.dispose()


def test_update_delete_and_clear_default_preserve_tenant_boundaries(monkeypatch):
    monkeypatch.delenv("SYSTEM_AES_KEY", raising=False)
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                [
                    model_row("keep", 7, is_default=True),
                    model_row("clear", 7, is_default=True),
                    model_row("other", 8, is_default=True),
                    model_row("builtin", 10000, is_default=True, is_builtin=True),
                ],
            )

        repository.clear_default_by_type(7, "Embedding", exclude_id="keep")
        assert repository.get_by_id(7, "keep")["is_default"] is True
        assert repository.get_by_id(7, "clear")["is_default"] is False
        assert repository.get_by_id(8, "other")["is_default"] is True
        assert repository.get_by_id(7, "builtin")["is_default"] is True

        row = repository.get_by_id(7, "keep")
        row["display_name"] = "Primary"
        repository.update(row)
        assert repository.get_by_id(7, "keep")["display_name"] == "Primary"

        repository.update({"id": "keep", "tenant_id": 8, "name": "stolen"})
        assert repository.get_by_id(7, "keep")["name"] == "keep"

        repository.delete(8, "keep")
        assert repository.get_by_id(7, "keep") is not None
        repository.delete(7, "keep")
        assert repository.get_by_id(7, "keep") is None
    finally:
        engine.dispose()


def test_malformed_model_parameters_fail_the_row_load():
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                [
                    model_row("bad-object", 7, parameters=[]),
                    model_row("bad-field", 7, parameters={"supports_vision": "false"}),
                ],
            )

        with pytest.raises(ModelRepositoryError, match="JSON object"):
            repository.get_by_id(7, "bad-object")
        with pytest.raises(ModelRepositoryError, match="supports_vision"):
            repository.get_by_id(7, "bad-field")
    finally:
        engine.dispose()


def test_parameter_map_null_values_match_go_zero_value_behavior():
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                model_row(
                    "null-map-value",
                    7,
                    parameters={"extra_config": {"region": None}},
                ),
            )

        row = repository.get_by_id(7, "null-map-value")

        assert row["parameters"]["extra_config"] == {"region": ""}
    finally:
        engine.dispose()


def test_model_service_resolves_and_builds_embedding_from_sql_model_row(monkeypatch):
    monkeypatch.delenv("SYSTEM_AES_KEY", raising=False)
    engine, repository = make_repository()
    try:
        repository.create(
            {
                "id": "sql-embedding",
                "tenant_id": 31,
                "name": "embedding-v1",
                "type": "Embedding",
                "source": "remote",
                "status": "active",
                "parameters": {
                    "base_url": "https://embed.example.test/v1",
                    "embedding_parameters": {"dimension": 1024},
                },
            }
        )
        built = []
        service = ModelService(
            repository,
            embedding_factory=lambda config: built.append(config) or object(),
        )

        identity = service.resolve_embedding_identity(31, "sql-embedding")
        embedder = service.get_embedding_model_for_tenant(31, "sql-embedding")

        assert identity.key == "embedding-v1|https://embed.example.test/v1|1024"
        assert identity.dimension == 1024
        assert embedder is not None
        assert built[0].model_id == "sql-embedding"
        assert built[0].dimensions == 1024
    finally:
        engine.dispose()


def test_model_service_copies_sql_model_credentials_with_new_identity(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        repository.create(
            {
                "id": "source-model",
                "tenant_id": 31,
                "name": "gpt-4o",
                "display_name": "Primary",
                "type": "KnowledgeQA",
                "source": "remote",
                "status": "active",
                "is_default": True,
                "parameters": {
                    "base_url": "https://api.example.test/v1",
                    "api_key": "source-api-key",
                },
            }
        )

        copied = ModelService(repository).copy_model(31, "source-model", "Secondary")
        persisted = repository.get_by_id(31, copied["id"])

        assert copied["id"] != "source-model"
        assert persisted["name"] == "gpt-4o"
        assert persisted["display_name"] == "Secondary"
        assert persisted["tenant_id"] == 31
        assert persisted["is_default"] is False
        assert persisted["parameters"]["api_key"] == "source-api-key"
        assert repository.get_by_id(31, "source-model")["is_default"] is True
    finally:
        engine.dispose()


def test_model_service_update_persists_builtin_runtime_override():
    engine, repository = make_repository()
    try:
        with sessionmaker(bind=engine).begin() as session:
            session.execute(
                insert(models),
                model_row(
                    "builtin-chat",
                    10000,
                    type="KnowledgeQA",
                    is_builtin=True,
                    managed_by="yaml",
                ),
            )

        update = repository.get_by_id(7, "builtin-chat")
        update["tenant_id"] = 7
        update["name"] = "runtime-override"
        ModelService(repository).update_model(7, update, system_admin=True)

        persisted = repository.get_by_id(7, "builtin-chat")
        assert persisted["tenant_id"] == 10000
        assert persisted["is_builtin"] is True
        assert persisted["managed_by"] == ""
        assert persisted["name"] == "runtime-override"
    finally:
        engine.dispose()


def test_model_service_credentials_round_trip_through_encrypted_sql_storage(
    monkeypatch,
):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        repository.create(
            {
                "id": "credential-model",
                "tenant_id": 31,
                "name": "gpt-4o",
                "type": "KnowledgeQA",
                "source": "remote",
                "parameters": {"api_key": "old-key", "app_secret": "old-secret"},
            }
        )
        service = ModelService(repository)

        updated = service.update_model_credentials(
            31, "credential-model", api_key="rotated-key"
        )
        with sessionmaker(bind=engine)() as session:
            stored = session.execute(
                select(models.c.parameters).where(models.c.id == "credential-model")
            ).scalar_one()

        assert updated["parameters"]["api_key"] == "rotated-key"
        assert updated["parameters"]["app_secret"] == "old-secret"
        assert stored["api_key"].startswith("enc:v1:")
        assert stored["app_secret"].startswith("enc:v1:")
        assert "rotated-key" not in str(stored)

        service.clear_model_credential(31, "credential-model", "app_secret")
        assert repository.get_by_id(31, "credential-model")["parameters"] == {
            "api_key": "rotated-key",
            "app_secret": "",
        }
    finally:
        engine.dispose()
