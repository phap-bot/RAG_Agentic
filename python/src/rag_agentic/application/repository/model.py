"""Tenant-scoped SQL persistence for AI model definitions.

This mirrors ``internal/application/repository/model.go``. The repository
returns decrypted model credentials with Go's lenient row-load behavior so a
rotated key does not hide otherwise usable model metadata.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, MutableMapping
from datetime import datetime, timezone
import json
import logging
import os
import uuid

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    insert,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

logger = logging.getLogger(__name__)
metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")
_ENC_PREFIX = "enc:v1:"

models = Table(
    "models",
    metadata,
    Column("id", String(64), primary_key=True),
    Column("tenant_id", Integer, nullable=False),
    Column("name", String(255), nullable=False),
    Column("display_name", String(255), nullable=False, default=""),
    Column("type", String(50), nullable=False),
    Column("source", String(50), nullable=False),
    Column("description", Text),
    Column("parameters", _json_type, nullable=False),
    Column("is_default", Boolean, nullable=False, default=False),
    Column("is_builtin", Boolean, nullable=False, default=False),
    Column("managed_by", String(32), nullable=False, default=""),
    Column("status", String(50), nullable=False, default="active"),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
    Column("deleted_at", DateTime(timezone=True)),
)
Index("idx_models_type", models.c.type)
Index("idx_models_source", models.c.source)
Index("idx_models_is_builtin", models.c.is_builtin)


class ModelRepositoryError(RuntimeError):
    """A model row could not be read or written."""


class SQLModelRepository:
    """Persist models with tenant/builtin visibility and soft-delete parity."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def create(self, model: Mapping[str, object]) -> None:
        now = datetime.now(timezone.utc)
        values = _model_values(model, encrypt_secrets=True)
        model_id = str(model.get("id") or uuid.uuid4())
        values["id"] = model_id
        values.setdefault("display_name", "")
        values.setdefault("description", "")
        values.setdefault("is_default", False)
        values.setdefault("is_builtin", False)
        values.setdefault("managed_by", "")
        values.setdefault("status", "active")
        values.setdefault("created_at", now)
        values.setdefault("updated_at", now)
        values.setdefault("deleted_at", None)
        if isinstance(model, MutableMapping):
            model["id"] = model_id
            model.setdefault("created_at", values["created_at"])
            model.setdefault("updated_at", values["updated_at"])
        try:
            with self._sessions.begin() as session:
                session.execute(insert(models).values(**values))
        except Exception as exc:
            raise ModelRepositoryError("create model") from exc

    def get_by_id(self, tenant_id: int, model_id: str) -> dict[str, object] | None:
        statement = select(models).where(
            models.c.id == model_id,
            models.c.deleted_at.is_(None),
            (models.c.tenant_id == tenant_id) | models.c.is_builtin.is_(True),
        )
        try:
            with self._sessions() as session:
                row = session.execute(statement).mappings().first()
        except Exception as exc:
            raise ModelRepositoryError("get model by ID") from exc
        return _model_record(row) if row is not None else None

    def list(
        self,
        tenant_id: int,
        model_type: str = "",
        source: str = "",
    ) -> list[dict[str, object]]:
        statement = select(models).where(
            models.c.deleted_at.is_(None),
            (models.c.tenant_id == tenant_id) | models.c.is_builtin.is_(True),
        )
        if model_type:
            statement = statement.where(models.c.type == model_type)
        if source:
            statement = statement.where(models.c.source == source)
        try:
            with self._sessions() as session:
                rows = session.execute(statement).mappings().all()
        except Exception as exc:
            raise ModelRepositoryError("list models") from exc
        return [_model_record(row) for row in rows]

    def update(self, model: Mapping[str, object]) -> None:
        model_id = str(model.get("id") or "")
        tenant_id = model.get("tenant_id")
        if not model_id or tenant_id is None:
            return
        values = _model_values(model, encrypt_secrets=True)
        values.pop("id", None)
        values.setdefault("name", "")
        values.setdefault("display_name", "")
        values.setdefault("type", "")
        values.setdefault("source", "")
        values.setdefault("description", "")
        values.setdefault("is_default", False)
        values.setdefault("is_builtin", False)
        values.setdefault("managed_by", "")
        values.setdefault("status", "")
        values["updated_at"] = datetime.now(timezone.utc)
        if isinstance(model, MutableMapping):
            model["updated_at"] = values["updated_at"]
        try:
            with self._sessions.begin() as session:
                session.execute(
                    update(models)
                    .where(
                        models.c.id == model_id,
                        models.c.tenant_id == tenant_id,
                        models.c.deleted_at.is_(None),
                    )
                    .values(**values)
                )
        except Exception as exc:
            raise ModelRepositoryError("update model") from exc

    def delete(self, tenant_id: int, model_id: str) -> None:
        try:
            with self._sessions.begin() as session:
                session.execute(
                    update(models)
                    .where(
                        models.c.id == model_id,
                        models.c.tenant_id == tenant_id,
                        models.c.deleted_at.is_(None),
                    )
                    .values(deleted_at=datetime.now(timezone.utc))
                )
        except Exception as exc:
            raise ModelRepositoryError("delete model") from exc

    def clear_default_by_type(
        self,
        tenant_id: int,
        model_type: str,
        exclude_id: str = "",
    ) -> None:
        statement = update(models).where(
            models.c.tenant_id == tenant_id,
            models.c.type == model_type,
            models.c.is_default.is_(True),
            models.c.deleted_at.is_(None),
        )
        if exclude_id:
            statement = statement.where(models.c.id != exclude_id)
        try:
            with self._sessions.begin() as session:
                session.execute(statement.values(is_default=False))
        except Exception as exc:
            raise ModelRepositoryError("clear default model by type") from exc

    # Name consumed by the application-level ModelService port.
    def list_for_tenant(self, tenant_id: int) -> list[dict[str, object]]:
        return self.list(tenant_id)

    def get_workspace_default_settings(
        self, tenant_id: int
    ) -> dict[str, object] | None:
        """Read tenant JSON defaults without taking ownership of tenant schema."""
        try:
            with self._sessions() as session:
                row = (
                    session.execute(
                        text(
                            "SELECT default_settings FROM tenants WHERE id = :tenant_id"
                        ),
                        {"tenant_id": tenant_id},
                    )
                    .mappings()
                    .first()
                )
        except Exception as exc:
            raise ModelRepositoryError("get workspace default model settings") from exc
        if row is None or row["default_settings"] is None:
            return None
        settings = row["default_settings"]
        if isinstance(settings, str):
            try:
                settings = json.loads(settings)
            except json.JSONDecodeError as exc:
                raise ModelRepositoryError(
                    "decode workspace default model settings"
                ) from exc
        if not isinstance(settings, Mapping):
            raise ModelRepositoryError(
                "workspace default model settings must be an object"
            )
        return dict(settings)


def _model_values(
    model: Mapping[str, object], *, encrypt_secrets: bool
) -> dict[str, object]:
    values = {
        key: model[key]
        for key in (
            "id",
            "tenant_id",
            "name",
            "display_name",
            "type",
            "source",
            "description",
            "is_default",
            "is_builtin",
            "managed_by",
            "status",
            "created_at",
            "updated_at",
            "deleted_at",
        )
        if key in model
    }
    parameters = model.get("parameters") or {}
    if not isinstance(parameters, Mapping):
        raise ValueError("model parameters must be an object")
    normalized = dict(parameters)
    if encrypt_secrets:
        key = _system_aes_key()
        for field in ("api_key", "app_secret"):
            secret = normalized.get(field)
            if secret is None:
                continue
            if not isinstance(secret, str):
                raise ValueError(f"model parameters {field} must be a string")
            normalized[field] = _encrypt_stored_secret(secret, key)
    values["parameters"] = normalized
    return values


def _model_record(row: Mapping[str, object]) -> dict[str, object]:
    parameters = row["parameters"]
    if isinstance(parameters, str):
        try:
            parameters = json.loads(parameters)
        except json.JSONDecodeError as exc:
            raise ModelRepositoryError("decode model parameters") from exc
    if not isinstance(parameters, Mapping):
        raise ModelRepositoryError("model parameters must be a JSON object")
    decrypted = dict(parameters)
    _validate_model_parameters(decrypted)
    for field in ("extra_config", "custom_headers"):
        config = decrypted.get(field)
        if isinstance(config, Mapping):
            decrypted[field] = {
                key: "" if value is None else value for key, value in config.items()
            }
    for field in ("api_key", "app_secret"):
        secret = decrypted.get(field)
        if secret is None:
            continue
        if not isinstance(secret, str):
            raise ModelRepositoryError(f"model parameters {field} must be a string")
        plain, ok = _decrypt_stored_secret_lenient(secret, _system_aes_key())
        if not ok:
            logger.warning(
                "[crypto] model parameters %s: decrypt failed (SYSTEM_AES_KEY missing/rotated?), treating as unconfigured",
                field,
            )
            plain = ""
        decrypted[field] = plain
    return {
        "id": row["id"],
        "tenant_id": int(row["tenant_id"]),
        "name": row["name"],
        "display_name": row["display_name"] or "",
        "type": row["type"],
        "source": row["source"],
        "description": row["description"] or "",
        "parameters": decrypted,
        "is_default": bool(row["is_default"]),
        "is_builtin": bool(row["is_builtin"]),
        "managed_by": row["managed_by"] or "",
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "deleted_at": row["deleted_at"],
    }


def _validate_model_parameters(parameters: Mapping[str, object]) -> None:
    string_fields = (
        "base_url",
        "api_key",
        "interface_type",
        "parameter_size",
        "provider",
        "app_id",
        "app_secret",
    )
    for field in string_fields:
        value = parameters.get(field)
        if value is not None and not isinstance(value, str):
            raise ModelRepositoryError(f"model parameters {field} must be a string")

    boolean_fields = ("supports_vision",)
    for field in boolean_fields:
        value = parameters.get(field)
        if value is not None and type(value) is not bool:
            raise ModelRepositoryError(f"model parameters {field} must be a boolean")

    integer_fields = ("context_window", "max_output_tokens", "max_concurrency")
    for field in integer_fields:
        _validate_optional_integer(parameters.get(field), field)

    embedding = parameters.get("embedding_parameters")
    if embedding is not None:
        if not isinstance(embedding, Mapping):
            raise ModelRepositoryError(
                "model parameters embedding_parameters must be an object"
            )
        for field in ("dimension", "truncate_prompt_tokens"):
            _validate_optional_integer(embedding.get(field), f"embedding_parameters.{field}")
        override = embedding.get("supports_dimension_override")
        if override is not None and type(override) is not bool:
            raise ModelRepositoryError(
                "model parameters embedding_parameters.supports_dimension_override must be a boolean"
            )

    for field in ("extra_config", "custom_headers"):
        value = parameters.get(field)
        if value is None:
            continue
        if not isinstance(value, Mapping) or any(
            not isinstance(key, str) or item is not None and not isinstance(item, str)
            for key, item in value.items()
        ):
            raise ModelRepositoryError(
                f"model parameters {field} must map strings to strings"
            )

    spec = parameters.get("spec")
    if spec is None:
        return
    if not isinstance(spec, Mapping):
        raise ModelRepositoryError("model parameters spec must be an object")
    api = spec.get("api")
    if api is not None and not isinstance(api, str):
        raise ModelRepositoryError("model parameters spec.api must be a string")
    reasoning = spec.get("reasoning")
    if reasoning is not None and type(reasoning) is not bool:
        raise ModelRepositoryError("model parameters spec.reasoning must be a boolean")
    inputs = spec.get("input")
    if inputs is not None and (
        not isinstance(inputs, list) or any(not isinstance(item, str) for item in inputs)
    ):
        raise ModelRepositoryError("model parameters spec.input must be a string array")
    for field in ("context_window", "max_output_tokens"):
        _validate_optional_integer(spec.get(field), f"spec.{field}")
    thinking_levels = spec.get("thinking_levels")
    if thinking_levels is not None and (
        not isinstance(thinking_levels, Mapping)
        or any(
            not isinstance(key, str) or value is not None and not isinstance(value, str)
            for key, value in thinking_levels.items()
        )
    ):
        raise ModelRepositoryError(
            "model parameters spec.thinking_levels must map strings to optional strings"
        )
    compat = spec.get("compat")
    if compat is not None and not isinstance(compat, Mapping):
        raise ModelRepositoryError("model parameters spec.compat must be an object")


def _validate_optional_integer(value: object, field: str) -> None:
    if value is not None and (type(value) is not int or not -(1 << 63) <= value <= (1 << 63) - 1):
        raise ModelRepositoryError(f"model parameters {field} must be an integer")


def _system_aes_key() -> bytes | None:
    key = os.getenv("SYSTEM_AES_KEY", "").encode("utf-8")
    return key if len(key) == 32 else None


def _encrypt_stored_secret(secret: str, key: bytes | None) -> str:
    if not secret or key is None or secret.startswith(_ENC_PREFIX):
        return secret
    nonce = os.urandom(12)
    encrypted = AESGCM(key).encrypt(nonce, secret.encode("utf-8"), None)
    encoded = base64.urlsafe_b64encode(nonce + encrypted).decode("ascii").rstrip("=")
    return _ENC_PREFIX + encoded


def _decrypt_stored_secret_lenient(
    value: str, key: bytes | None
) -> tuple[str, bool]:
    if not value or not value.startswith(_ENC_PREFIX):
        return value, True
    if key is None:
        return "", False
    try:
        encoded = value.removeprefix(_ENC_PREFIX)
        if "=" in encoded:
            return "", False
        payload = base64.b64decode(
            encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True
        )
        if len(payload) < 28:
            return "", False
        plain = AESGCM(key).decrypt(payload[:12], payload[12:], None)
        return plain.decode("utf-8"), True
    except Exception:
        return "", False


__all__ = ["ModelRepositoryError", "SQLModelRepository", "metadata", "models"]
