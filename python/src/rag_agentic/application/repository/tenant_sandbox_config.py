"""Tenant-scoped sandbox config persistence and credential-at-rest handling."""

from __future__ import annotations

import base64
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    JSON,
    MetaData,
    String,
    Table,
    delete,
    insert,
    select,
    update,
)
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import TypeDecorator


logger = logging.getLogger(__name__)
SANDBOX_CORDON_LEASE = timedelta(minutes=2)
SANDBOX_CONFIG_TABLE = "tenant_sandbox_configs"
_ENCRYPTED_PREFIX = "enc:v1:"

metadata = MetaData()


class SandboxConfigCordonedError(RuntimeError):
    """A config has a fresh cordon or the caller no longer owns its stamp."""


def _system_aes_key() -> bytes | None:
    raw = os.getenv("SYSTEM_AES_KEY", "")
    if not raw:
        return None
    if len(raw.encode("utf-8")) == 32:
        return raw.encode("utf-8")
    if len(raw) == 64:
        try:
            key = bytes.fromhex(raw)
            if len(key) == 32:
                return key
        except ValueError:
            pass
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            key = decoder(raw + "=" * (-len(raw) % 4))
        except Exception:
            continue
        if len(key) == 32:
            return key
    return None


def get_system_aes_key() -> bytes | None:
    """Return the configured AES-256 key for persistence preflight checks."""
    return _system_aes_key()


def _encrypt_secret(value: str, key: bytes | None) -> str:
    if not value or key is None or value.startswith(_ENCRYPTED_PREFIX):
        return value
    nonce = os.urandom(12)
    encrypted = AESGCM(key).encrypt(nonce, value.encode("utf-8"), None)
    token = base64.urlsafe_b64encode(nonce + encrypted).decode("ascii").rstrip("=")
    return _ENCRYPTED_PREFIX + token


def _decrypt_secret(value: str, key: bytes | None) -> tuple[str, bool]:
    if not value or not value.startswith(_ENCRYPTED_PREFIX):
        return value, True
    if key is None:
        return "", False
    try:
        token = value.removeprefix(_ENCRYPTED_PREFIX)
        if "=" in token:
            return "", False
        payload = base64.b64decode(
            token + "=" * (-len(token) % 4), altchars=b"-_", validate=True
        )
        if len(payload) < 28:
            return "", False
        plain = AESGCM(key).decrypt(payload[:12], payload[12:], None)
        return plain.decode("utf-8"), True
    except Exception:
        return "", False


def _transform_config_secrets(config: dict[str, Any], transform) -> dict[str, Any]:
    """Copy and transform exactly the fields Go marks as secret-bearing."""
    result = deepcopy(config)
    for provider in ("cube", "e2b"):
        section = result.get(provider)
        if isinstance(section, dict):
            value = section.get("api_key")
            if isinstance(value, str):
                section["api_key"] = transform(value, f"{provider}.api_key")

    env_vars = result.get("env_vars")
    if isinstance(env_vars, dict):
        result["env_vars"] = {
            name: transform(value, f"env_vars.{name}") if isinstance(value, str) else value
            for name, value in env_vars.items()
        }

    network = result.get("network")
    if isinstance(network, dict):
        cube_rules = network.get("cube_rules")
        if isinstance(cube_rules, list):
            for rule in cube_rules:
                if not isinstance(rule, dict) or not isinstance(rule.get("inject"), list):
                    continue
                for injection in rule["inject"]:
                    if isinstance(injection, dict) and isinstance(injection.get("secret"), str):
                        injection["secret"] = transform(
                            injection["secret"], "network.injected_header"
                        )
        host_rules = network.get("e2b_host_rules")
        if isinstance(host_rules, list):
            for rule in host_rules:
                if not isinstance(rule, dict) or not isinstance(rule.get("headers"), dict):
                    continue
                rule["headers"] = {
                    name: transform(value, "network.injected_header")
                    if isinstance(value, str)
                    else value
                    for name, value in rule["headers"].items()
                }
    return result


class _EncryptedSandboxConfig(TypeDecorator[dict[str, Any]]):
    impl = JSON
    cache_ok = True

    def process_bind_param(self, value: dict[str, Any] | None, dialect) -> dict[str, Any] | None:
        if value is None:
            return None
        if not isinstance(value, dict):
            raise TypeError("tenant sandbox config must be a JSON object")
        key = _system_aes_key()
        return _transform_config_secrets(
            value, lambda secret, _label: _encrypt_secret(secret, key)
        )

    def process_result_value(self, value: Any, dialect) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, (bytes, str)):
            value = json.loads(value)
        if not isinstance(value, dict):
            raise TypeError("tenant sandbox config must be a JSON object")
        key = _system_aes_key()

        def decrypt(secret: str, label: str) -> str:
            plain, ok = _decrypt_secret(secret, key)
            if not ok:
                logger.warning(
                    "[crypto] tenant_sandbox_config.%s: decrypt failed "
                    "(SYSTEM_AES_KEY missing/rotated?), treating as unconfigured",
                    label,
                )
            return plain

        return _transform_config_secrets(value, decrypt)


tenant_sandbox_configs = Table(
    SANDBOX_CONFIG_TABLE,
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("name", String(255), nullable=False),
    Column("description", String),
    Column("sandbox_type", String(32), nullable=False),
    Column("config", _EncryptedSandboxConfig()),
    Column("cordoned_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)


@dataclass(slots=True)
class TenantSandboxConfigEntity:
    id: str
    tenant_id: int
    name: str
    sandbox_type: str
    config: dict[str, Any] | None = None
    description: str = ""
    cordoned_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    deleted_at: datetime | None = None

    def is_cordoned(
        self, now: datetime, lease: timedelta = SANDBOX_CORDON_LEASE
    ) -> bool:
        if self.cordoned_at is None:
            return False
        return _utc(now) - _utc(self.cordoned_at) < lease


class TenantSandboxConfigRepository:
    """Tenant config repository; all reads return decoded secret fields."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create(self, entity: TenantSandboxConfigEntity) -> None:
        with self._session_factory.begin() as db:
            db.execute(insert(tenant_sandbox_configs).values(**_entity_values(entity)))

    def get_by_id(self, tenant_id: int, config_id: str) -> TenantSandboxConfigEntity | None:
        with self._session_factory() as db:
            row = db.execute(
                select(tenant_sandbox_configs).where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
            ).mappings().first()
        return _entity(row)

    def list_by_tenant(self, tenant_id: int) -> list[TenantSandboxConfigEntity]:
        with self._session_factory() as db:
            rows = db.execute(
                select(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
                .order_by(tenant_sandbox_configs.c.created_at.asc())
            ).mappings()
            return [_entity(row) for row in rows if row is not None]

    def list_all(self) -> list[TenantSandboxConfigEntity]:
        with self._session_factory() as db:
            rows = db.execute(
                select(tenant_sandbox_configs)
                .where(tenant_sandbox_configs.c.deleted_at.is_(None))
                .order_by(
                    tenant_sandbox_configs.c.tenant_id.asc(),
                    tenant_sandbox_configs.c.created_at.asc(),
                )
            ).mappings()
            return [_entity(row) for row in rows if row is not None]

    def update(self, entity: TenantSandboxConfigEntity) -> None:
        updated_at = datetime.now(timezone.utc)
        with self._session_factory.begin() as db:
            db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == entity.tenant_id,
                    tenant_sandbox_configs.c.id == entity.id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
                .values(
                    name=entity.name,
                    description=entity.description,
                    sandbox_type=entity.sandbox_type,
                    config=entity.config,
                    updated_at=updated_at,
                )
            )

    def soft_delete(self, tenant_id: int, config_id: str) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
                .values(deleted_at=datetime.now(timezone.utc))
            )

    def delete_with_user_machines(
        self, tenant_id: int, config_id: str, allocation_repository: Any | None = None
    ) -> None:
        """Drop user-machine rows and soft-delete the config atomically when possible."""
        if allocation_repository is None:
            self.soft_delete(tenant_id, config_id)
            return
        allocation_factory = getattr(allocation_repository, "_session_factory", None)
        if allocation_factory is self._session_factory:
            from rag_agentic.application.repository.sandbox_allocation import machines

            with self._session_factory.begin() as db:
                db.execute(
                    delete(machines).where(
                        machines.c.config_tenant_id == tenant_id,
                        machines.c.config_id == config_id,
                    )
                )
                db.execute(
                    update(tenant_sandbox_configs)
                    .where(
                        tenant_sandbox_configs.c.tenant_id == tenant_id,
                        tenant_sandbox_configs.c.id == config_id,
                        tenant_sandbox_configs.c.deleted_at.is_(None),
                    )
                    .values(deleted_at=datetime.now(timezone.utc))
                )
            return
        allocation_repository.delete_user_machines_by_config(tenant_id, config_id)
        self.soft_delete(tenant_id, config_id)

    def set_cordon(self, tenant_id: int, config_id: str, at: datetime) -> None:
        at = _utc(at)
        with self._session_factory.begin() as db:
            result = db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                    (tenant_sandbox_configs.c.cordoned_at.is_(None))
                    | (tenant_sandbox_configs.c.cordoned_at < at - SANDBOX_CORDON_LEASE),
                )
                .values(cordoned_at=at)
            )
            if result.rowcount == 0:
                raise SandboxConfigCordonedError(
                    "sandbox config is being modified by another request"
                )

    def refresh_cordon(
        self, tenant_id: int, config_id: str, previous: datetime, next_at: datetime
    ) -> None:
        with self._session_factory.begin() as db:
            result = db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                    tenant_sandbox_configs.c.cordoned_at == _utc(previous),
                )
                .values(cordoned_at=_utc(next_at))
            )
            if result.rowcount == 0:
                raise SandboxConfigCordonedError(
                    "sandbox config is being modified by another request"
                )

    def clear_cordon(self, tenant_id: int, config_id: str) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                )
                .values(cordoned_at=None)
            )

    def clear_cordon_if(self, tenant_id: int, config_id: str, at: datetime) -> None:
        with self._session_factory.begin() as db:
            db.execute(
                update(tenant_sandbox_configs)
                .where(
                    tenant_sandbox_configs.c.tenant_id == tenant_id,
                    tenant_sandbox_configs.c.id == config_id,
                    tenant_sandbox_configs.c.deleted_at.is_(None),
                    tenant_sandbox_configs.c.cordoned_at == _utc(at),
                )
                .values(cordoned_at=None)
            )


TenantSandboxConfigReader = TenantSandboxConfigRepository


def _entity_values(entity: TenantSandboxConfigEntity) -> dict[str, Any]:
    return {
        "id": entity.id,
        "tenant_id": entity.tenant_id,
        "name": entity.name,
        "description": entity.description,
        "sandbox_type": entity.sandbox_type,
        "config": entity.config,
        "cordoned_at": entity.cordoned_at,
        "created_at": _utc(entity.created_at),
        "updated_at": _utc(entity.updated_at),
        "deleted_at": entity.deleted_at,
    }


def _entity(row: Any) -> TenantSandboxConfigEntity | None:
    if row is None:
        return None
    return TenantSandboxConfigEntity(
        id=str(row["id"]),
        tenant_id=int(row["tenant_id"]),
        name=str(row["name"]),
        description=str(row["description"] or ""),
        sandbox_type=str(row["sandbox_type"]),
        config=row["config"],
        cordoned_at=_optional_utc(row["cordoned_at"]),
        created_at=_utc(row["created_at"]),
        updated_at=_utc(row["updated_at"]),
        deleted_at=_optional_utc(row["deleted_at"]),
    )


def _optional_utc(value: datetime | None) -> datetime | None:
    return _utc(value) if value is not None else None


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = [
    "SANDBOX_CORDON_LEASE",
    "SandboxConfigCordonedError",
    "TenantSandboxConfigEntity",
    "TenantSandboxConfigRepository",
    "TenantSandboxConfigReader",
    "metadata",
    "tenant_sandbox_configs",
]
