from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.session_sandbox_pin import (
    SandboxPin,
    SessionSandboxPinner,
    sessions,
)


@pytest.fixture
def pinner():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    sessions.create(engine)
    factory = sessionmaker(engine)
    with factory.begin() as db:
        db.execute(
            insert(sessions),
            [
                {"id": "s-1", "sandbox_config_id": None, "sandbox_config_tenant_id": 0,
                 "deleted_at": None},
                {"id": "s-deleted", "sandbox_config_id": None, "sandbox_config_tenant_id": 0,
                 "deleted_at": datetime.now(timezone.utc)},
            ],
        )
    try:
        yield SessionSandboxPinner(factory), factory
    finally:
        engine.dispose()


def test_pin_claims_unset_row_and_normalizes_config_id(pinner):
    store, _ = pinner
    assert store.pin("s-1", SandboxPin("  cfg-a  ", 17)) == SandboxPin("cfg-a", 17)
    assert store.read("s-1") == SandboxPin("cfg-a", 17)


def test_pin_adopts_first_writer_and_preserves_owner(pinner):
    store, _ = pinner
    assert store.pin("s-1", SandboxPin("cfg-a", 17)) == SandboxPin("cfg-a", 17)
    assert store.pin("s-1", SandboxPin("cfg-b", 99)) == SandboxPin("cfg-a", 17)


def test_pin_with_empty_config_leaves_session_unpinned(pinner):
    store, _ = pinner
    assert store.pin("s-1", SandboxPin("  ", 17)).is_zero
    assert store.read("s-1").is_zero


def test_pin_missing_or_soft_deleted_session_is_an_error(pinner):
    store, _ = pinner
    with pytest.raises(LookupError, match="session 'missing' not found"):
        store.pin("missing", SandboxPin("cfg-a"))
    with pytest.raises(LookupError, match="session 's-deleted' not found"):
        store.pin("s-deleted", SandboxPin("cfg-a"))
    assert store.read("missing").is_zero
    assert store.read("s-deleted").is_zero


def test_clear_removes_pin_and_owner(pinner):
    store, _ = pinner
    store.pin("s-1", SandboxPin("cfg-a", 17))
    store.clear("s-1")
    assert store.read("s-1").is_zero


def test_record_owner_only_fills_legacy_zero_owner(pinner):
    store, _ = pinner
    store.pin("s-1", SandboxPin("cfg-a"))
    store.record_owner("s-1", 17)
    assert store.read("s-1") == SandboxPin("cfg-a", 17)

    store.record_owner("s-1", 99)
    assert store.read("s-1") == SandboxPin("cfg-a", 17)
    store.record_owner("missing", 5)
    store.record_owner("s-1", 0)


def test_tenant_fallback_and_zero_pin_semantics():
    assert SandboxPin().is_zero
    assert SandboxPin("  ").is_zero
    assert SandboxPin("cfg-a").tenant_or(7) == 7
    assert SandboxPin("cfg-a", 99).tenant_or(7) == 99
