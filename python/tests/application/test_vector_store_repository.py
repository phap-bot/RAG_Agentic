from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.vector_store import (
    SQLVectorStoreRepository,
    VectorStoreRepositoryError,
    metadata,
    vector_stores,
)


AES_KEY = "0123456789abcdef0123456789abcdef"


def make_repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    return engine, SQLVectorStoreRepository(sessionmaker(bind=engine))


def store_row(identifier, tenant_id, **extra):
    return {
        "id": identifier,
        "name": identifier,
        "engine_type": "elasticsearch",
        "connection_config": {"addr": "https://search.example:9200", "password": "secret"},
        "index_config": {"index_name": "vectors"},
        "tenant_id": tenant_id,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "deleted_at": None,
    } | extra


def test_create_get_and_list_are_tenant_scoped_and_connection_secret_is_encrypted(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        own = store_row("own", 7)
        repository.create(own)
        repository.create(store_row("other", 8))

        assert own["id"] == "own"
        assert repository.get_by_id(7, "own")["connection_config"]["password"] == "secret"
        assert repository.get_by_id(7, "other") is None
        assert [row["id"] for row in repository.list(7)] == ["own"]

        with sessionmaker(bind=engine)() as session:
            persisted = session.execute(
                select(vector_stores.c.connection_config).where(vector_stores.c.id == "own")
            ).scalar_one()
        assert persisted["password"].startswith("enc:v1:")
    finally:
        engine.dispose()


def test_update_changes_only_name_and_connection_update_is_separate():
    engine, repository = make_repository()
    try:
        repository.create(store_row("store", 7))
        repository.update(
            {
                "id": "store",
                "tenant_id": 7,
                "name": "renamed",
                "engine_type": "qdrant",
                "connection_config": {"addr": "must-not-change"},
                "index_config": {"index_name": "must-not-change"},
            }
        )
        after_name_update = repository.get_by_id(7, "store")
        assert after_name_update["name"] == "renamed"
        assert after_name_update["engine_type"] == "elasticsearch"
        assert after_name_update["connection_config"]["addr"] == "https://search.example:9200"
        assert after_name_update["index_config"] == {"index_name": "vectors"}

        repository.update_connection_config(
            {"id": "store", "tenant_id": 7, "connection_config": {"host": "qdrant", "port": 6334}}
        )
        after_config_update = repository.get_by_id(7, "store")
        assert after_config_update["connection_config"] == {"host": "qdrant", "port": 6334}
        assert after_config_update["index_config"] == {"index_name": "vectors"}
    finally:
        engine.dispose()


def test_delete_is_tenant_scoped_soft_delete_and_excludes_row_from_lists():
    engine, repository = make_repository()
    try:
        repository.create(store_row("store", 7))
        repository.delete(8, "store")
        assert repository.get_by_id(7, "store") is not None

        repository.delete(7, "store")
        assert repository.get_by_id(7, "store") is None
        assert repository.list(7) == []
    finally:
        engine.dispose()


def test_duplicate_detection_uses_go_endpoint_and_engine_index_defaults():
    engine, repository = make_repository()
    try:
        repository.create(
            store_row(
                "es",
                7,
                connection_config={"addr": "search.example"},
                index_config={},
            )
        )
        repository.create(
            store_row(
                "qdrant",
                7,
                engine_type="qdrant",
                connection_config={"host": "localhost", "port": 0},
                index_config={},
            )
        )
        assert repository.exists_by_endpoint_and_index(7, "elasticsearch", "search.example", "xwrag_default")
        assert repository.exists_by_endpoint_and_index(7, "qdrant", "localhost:6334", "weknora_embeddings")
        assert not repository.exists_by_endpoint_and_index(8, "elasticsearch", "search.example", "xwrag_default")
    finally:
        engine.dispose()


def test_encrypted_secrets_fail_closed_when_key_is_missing_or_rotated(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        repository.create(store_row("store", 7))
        monkeypatch.delenv("SYSTEM_AES_KEY")
        with pytest.raises(VectorStoreRepositoryError, match="SYSTEM_AES_KEY"):
            repository.get_by_id(7, "store")

        monkeypatch.setenv("SYSTEM_AES_KEY", "abcdef0123456789abcdef0123456789")
        with pytest.raises(VectorStoreRepositoryError, match="decrypt connection secret"):
            repository.get_by_id(7, "store")
    finally:
        engine.dispose()


def test_create_encrypts_api_key_with_go_compatible_format(monkeypatch):
    monkeypatch.setenv("SYSTEM_AES_KEY", AES_KEY)
    engine, repository = make_repository()
    try:
        repository.create(
            store_row(
                "store",
                7,
                connection_config={"api_key": "token", "password": ""},
            )
        )
        with sessionmaker(bind=engine)() as session:
            config = session.execute(
                select(vector_stores.c.connection_config).where(vector_stores.c.id == "store")
            ).scalar_one()
        assert config["api_key"].startswith("enc:v1:")
        assert repository.get_by_id(7, "store")["connection_config"]["api_key"] == "token"
    finally:
        engine.dispose()


def test_update_connection_config_is_tenant_scoped():
    engine, repository = make_repository()
    try:
        repository.create(store_row("store", 7))
        repository.update_connection_config(
            {"id": "store", "tenant_id": 8, "connection_config": {"addr": "wrong-tenant"}}
        )
        assert repository.get_by_id(7, "store")["connection_config"]["addr"] == "https://search.example:9200"
    finally:
        engine.dispose()
