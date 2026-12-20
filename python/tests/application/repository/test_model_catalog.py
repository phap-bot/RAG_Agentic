from datetime import datetime, timezone

import pytest
from sqlalchemy import insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.model_catalog import (
    CatalogVersionConflictError,
    ModelCatalogRepositoryError,
    SQLModelCatalogRepository,
    metadata,
    model_catalog_configs,
)


def _repository(tmp_path):
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{tmp_path / 'catalog.db'}")
    metadata.create_all(engine)
    sessions = sessionmaker(engine, expire_on_commit=False)
    with sessions.begin() as session:
        session.execute(
            insert(model_catalog_configs).values(
                id=1,
                version=0,
                overlay={"providers": {}},
                history=[],
                updated_by="",
                updated_at=datetime.now(timezone.utc),
            )
        )
    return SQLModelCatalogRepository(sessions), sessions


def test_catalog_repository_reads_and_cas_saves_singleton(tmp_path):
    repository, _sessions = _repository(tmp_path)

    initial = repository.get()
    assert initial["version"] == 0
    assert initial["overlay"] == {"providers": {}}
    assert repository.version() == 0

    repository.save(
        0,
        {
            "version": 1,
            "overlay": {"providers": {"openai": {"models": [{"id": "gpt-5"}]}}},
            "history": [{"version": 0, "overlay": {"providers": {}}}],
            "updated_by": "admin-1",
            "updated_at": datetime.now(timezone.utc),
        },
    )

    saved = repository.get()
    assert saved["version"] == 1
    assert saved["overlay"]["providers"]["openai"]["models"][0]["id"] == "gpt-5"
    assert saved["history"][0]["version"] == 0
    assert saved["updated_by"] == "admin-1"
    assert repository.version() == 1


def test_catalog_repository_rejects_stale_versions(tmp_path):
    repository, _sessions = _repository(tmp_path)
    repository.save(
        0,
        {
            "version": 1,
            "overlay": {"providers": {}},
            "history": [],
        },
    )

    with pytest.raises(CatalogVersionConflictError, match="changed"):
        repository.save(
            0,
            {"version": 2, "overlay": {"providers": {}}, "history": []},
        )


def test_catalog_repository_reports_missing_singleton_row(tmp_path):
    from sqlalchemy import create_engine

    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    metadata.create_all(engine)
    repository = SQLModelCatalogRepository(sessionmaker(engine))

    with pytest.raises(ModelCatalogRepositoryError, match="singleton row is missing"):
        repository.get()
    with pytest.raises(ModelCatalogRepositoryError, match="singleton row is missing"):
        repository.version()
