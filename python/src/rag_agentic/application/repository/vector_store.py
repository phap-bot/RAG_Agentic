"""Tenant-scoped SQL persistence for vector store connection metadata.

This mirrors ``internal/application/repository/vectorstore.go``. Connection
secrets use the same ``enc:v1:`` AES-GCM envelope as Go's
``types.ConnectionConfig``; unlike model parameters, malformed or undecryptable
stored secrets are errors because a partial connection config is unsafe to use.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
import json
import os
import uuid

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import BigInteger, Column, DateTime, Index, MetaData, String, Table, insert, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
_ENC_PREFIX = "enc:v1:"

vector_stores = Table(
    "vector_stores",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("name", String(255), nullable=False),
    Column("engine_type", String(50), nullable=False),
    Column("connection_config", _json_type, nullable=False, default=dict),
    Column("index_config", _json_type, nullable=False, default=dict),
    Column("tenant_id", BigInteger, nullable=False),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)
Index(
    "idx_vector_stores_name_tenant",
    vector_stores.c.name,
    vector_stores.c.tenant_id,
    unique=True,
    postgresql_where=vector_stores.c.deleted_at.is_(None),
    sqlite_where=vector_stores.c.deleted_at.is_(None),
)
Index("idx_vector_stores_tenant_id", vector_stores.c.tenant_id)
Index("idx_vector_stores_engine_type", vector_stores.c.engine_type)
Index("idx_vector_stores_deleted_at", vector_stores.c.deleted_at)


class VectorStoreRepositoryError(RuntimeError):
    """A vector store row could not be read, decoded, or written."""


class SQLVectorStoreRepository:
    """Persist vector store metadata with tenant-scoped access and strict secrets."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def create(self, store: MutableMapping[str, object]) -> None:
        now = datetime.now(timezone.utc)
        store_id = str(store.get("id") or uuid.uuid4())
        values = _store_values(store, encrypt_secrets=True)
        values["id"] = store_id
        values.setdefault("created_at", now)
        values.setdefault("updated_at", now)
        values.setdefault("deleted_at", None)
        store["id"] = store_id
        store.setdefault("created_at", values["created_at"])
        store.setdefault("updated_at", values["updated_at"])
        try:
            with self._sessions.begin() as session:
                session.execute(insert(vector_stores).values(**values))
        except Exception as exc:
            raise VectorStoreRepositoryError("create vector store") from exc

    def get_by_id(self, tenant_id: int, store_id: str) -> dict[str, object] | None:
        statement = select(vector_stores).where(
            vector_stores.c.id == store_id,
            vector_stores.c.tenant_id == tenant_id,
            vector_stores.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).mappings().first()
        except Exception as exc:
            raise VectorStoreRepositoryError("get vector store by ID") from exc
        return _store_record(row) if row is not None else None

    def list(self, tenant_id: int) -> list[dict[str, object]]:
        statement = (
            select(vector_stores)
            .where(
                vector_stores.c.tenant_id == tenant_id,
                vector_stores.c.deleted_at.is_(None),
            )
            .order_by(vector_stores.c.created_at.desc())
        )
        try:
            with self._sessions() as session:
                rows = session.execute(statement).mappings().all()
        except Exception as exc:
            raise VectorStoreRepositoryError("list vector stores") from exc
        return [_store_record(row) for row in rows]

    def update(self, store: Mapping[str, object]) -> None:
        store_id = str(store.get("id") or "")
        tenant_id = store.get("tenant_id")
        if not store_id or tenant_id is None:
            return
        name = store.get("name")
        if name is None:
            return
        statement = (
            update(vector_stores)
            .where(
                vector_stores.c.id == store_id,
                vector_stores.c.tenant_id == tenant_id,
                vector_stores.c.deleted_at.is_(None),
            )
            .values(name=name, updated_at=datetime.now(timezone.utc))
        )
        try:
            with self._sessions.begin() as session:
                session.execute(statement)
        except Exception as exc:
            raise VectorStoreRepositoryError("update vector store") from exc

    def update_connection_config(self, store: Mapping[str, object]) -> None:
        store_id = str(store.get("id") or "")
        tenant_id = store.get("tenant_id")
        if not store_id or tenant_id is None:
            return
        config = store.get("connection_config")
        if not isinstance(config, Mapping):
            raise ValueError("connection_config must be an object")
        statement = (
            update(vector_stores)
            .where(
                vector_stores.c.id == store_id,
                vector_stores.c.tenant_id == tenant_id,
                vector_stores.c.deleted_at.is_(None),
            )
            .values(connection_config=_connection_config(config, encrypt=True))
        )
        try:
            with self._sessions.begin() as session:
                session.execute(statement)
        except Exception as exc:
            raise VectorStoreRepositoryError("update vector store connection config") from exc

    def delete(self, tenant_id: int, store_id: str) -> None:
        statement = (
            update(vector_stores)
            .where(
                vector_stores.c.id == store_id,
                vector_stores.c.tenant_id == tenant_id,
                vector_stores.c.deleted_at.is_(None),
            )
            .values(deleted_at=datetime.now(timezone.utc))
        )
        try:
            with self._sessions.begin() as session:
                session.execute(statement)
        except Exception as exc:
            raise VectorStoreRepositoryError("delete vector store") from exc

    def exists_by_endpoint_and_index(
        self,
        tenant_id: int,
        engine_type: str,
        endpoint: str,
        index_name: str,
    ) -> bool:
        statement = select(vector_stores).where(
            vector_stores.c.tenant_id == tenant_id,
            vector_stores.c.engine_type == engine_type,
            vector_stores.c.deleted_at.is_(None),
        )
        try:
            with self._sessions() as session:
                rows = session.execute(statement).mappings().all()
        except Exception as exc:
            raise VectorStoreRepositoryError("check vector store endpoint and index") from exc
        return any(
            _connection_endpoint(record["connection_config"]) == endpoint
            and _effective_index_name(engine_type, record["index_config"]) == index_name
            for record in rows
        )


def _store_values(store: Mapping[str, object], *, encrypt_secrets: bool) -> dict[str, object]:
    values = {
        key: store[key]
        for key in ("id", "name", "engine_type", "tenant_id", "created_at", "updated_at", "deleted_at")
        if key in store
    }
    connection = store.get("connection_config") or {}
    index = store.get("index_config") or {}
    if not isinstance(connection, Mapping) or not isinstance(index, Mapping):
        raise ValueError("connection_config and index_config must be objects")
    values["connection_config"] = _connection_config(connection, encrypt=encrypt_secrets)
    values["index_config"] = dict(index)
    return values


def _store_record(row: Mapping[str, object]) -> dict[str, object]:
    connection = _decode_json_object(row["connection_config"], "connection_config")
    index = _decode_json_object(row["index_config"], "index_config")
    for field in ("password", "api_key"):
        secret = connection.get(field)
        if secret is None:
            continue
        if not isinstance(secret, str):
            raise VectorStoreRepositoryError(f"connection_config {field} must be a string")
        connection[field] = _decrypt_stored_secret(secret, _system_aes_key())
    return {
        "id": row["id"],
        "name": row["name"],
        "engine_type": row["engine_type"],
        "connection_config": connection,
        "index_config": index,
        "tenant_id": int(row["tenant_id"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "deleted_at": row["deleted_at"],
    }


def _decode_json_object(value: object, field: str) -> dict[str, object]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise VectorStoreRepositoryError(f"decode {field}") from exc
    if not isinstance(value, Mapping):
        raise VectorStoreRepositoryError(f"{field} must be a JSON object")
    return dict(value)


def _connection_config(config: Mapping[str, object], *, encrypt: bool) -> dict[str, object]:
    normalized = dict(config)
    if encrypt:
        key = _system_aes_key()
        for field in ("password", "api_key"):
            secret = normalized.get(field)
            if secret is not None and not isinstance(secret, str):
                raise ValueError(f"connection_config {field} must be a string")
            if isinstance(secret, str):
                normalized[field] = _encrypt_stored_secret(secret, key)
    return normalized


def _connection_endpoint(config: object) -> str:
    connection = _decode_json_object(config, "connection_config")
    addr = connection.get("addr", "")
    database = connection.get("database", "")
    host = connection.get("host", "")
    if isinstance(addr, str) and addr:
        return f"{addr}/{database}" if isinstance(database, str) and database else addr
    if isinstance(host, str) and host:
        port = connection.get("port") or 6334
        return f"{host}:{port}"
    if connection.get("use_default_connection") is True:
        return "__default_postgres__"
    return ""


def _effective_index_name(engine_type: str, config: object) -> str:
    index = _decode_json_object(config, "index_config")
    if engine_type == "elasticsearch":
        return str(index.get("index_name") or "xwrag_default")
    if engine_type in {"qdrant", "weaviate"}:
        return str(index.get("collection_prefix") or ("Weknora_embeddings" if engine_type == "weaviate" else "weknora_embeddings"))
    if engine_type in {"milvus", "tencent_vectordb"}:
        return str(index.get("collection_name") or "weknora_embeddings")
    if engine_type == "doris":
        return str(index.get("collection_prefix") or index.get("collection_name") or "weknora_embeddings")
    return str(index.get("index_name") or "")


def _system_aes_key() -> bytes | None:
    key = os.getenv("SYSTEM_AES_KEY", "").encode("utf-8")
    return key if len(key) == 32 else None


def _encrypt_stored_secret(secret: str, key: bytes | None) -> str:
    if not secret or key is None or secret.startswith(_ENC_PREFIX):
        return secret
    nonce = os.urandom(12)
    ciphertext = AESGCM(key).encrypt(nonce, secret.encode("utf-8"), None)
    encoded = base64.urlsafe_b64encode(nonce + ciphertext).decode("ascii").rstrip("=")
    return _ENC_PREFIX + encoded


def _decrypt_stored_secret(value: str, key: bytes | None) -> str:
    if not value or not value.startswith(_ENC_PREFIX):
        return value
    if key is None:
        raise VectorStoreRepositoryError("SYSTEM_AES_KEY missing or invalid")
    encoded = value.removeprefix(_ENC_PREFIX)
    if "=" in encoded:
        raise VectorStoreRepositoryError("invalid encrypted connection secret")
    try:
        payload = base64.b64decode(
            encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
        )
        if len(payload) < 28:
            raise ValueError("encrypted payload is too short")
        plaintext = AESGCM(key).decrypt(payload[:12], payload[12:], None)
        return plaintext.decode("utf-8")
    except Exception as exc:
        raise VectorStoreRepositoryError("could not decrypt connection secret") from exc


__all__ = [
    "SQLVectorStoreRepository",
    "VectorStoreRepositoryError",
    "metadata",
    "vector_stores",
]
