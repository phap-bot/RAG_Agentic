"""Owner-scoped SQLAlchemy repository for saved credential metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import BigInteger, Column, DateTime, Index, String, Table, Text, insert, select, update, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.models.credential_vault import CredentialVaultItem

_json_type = JSON().with_variant(JSONB(), "postgresql")
credential_vault_items = Table(
    "credential_vault_items",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("user_id", String(128), nullable=False),
    Column("kind", String(16), nullable=False, default="login"),
    Column("title", String(200), nullable=False),
    Column("site", String(255), nullable=False),
    Column("domains", _json_type, nullable=False, default=list),
    Column("username", String(256), nullable=False),
    Column("secret_ciphertext", Text, nullable=False),
    Column("last_used_at", DateTime(timezone=True)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("deleted_at", DateTime(timezone=True)),
)
Index("uq_credential_vault_items_owner_site_user", credential_vault_items.c.tenant_id,
      credential_vault_items.c.user_id, credential_vault_items.c.site, credential_vault_items.c.username,
      unique=True, sqlite_where=credential_vault_items.c.deleted_at.is_(None),
      postgresql_where=credential_vault_items.c.deleted_at.is_(None))
Index("idx_credential_vault_items_deleted_at", credential_vault_items.c.deleted_at)


class CredentialVaultRepositoryError(RuntimeError):
    pass


class CredentialVaultConflict(RuntimeError):
    pass


class CredentialVaultNotFound(LookupError):
    pass


class SQLCredentialVaultRepository:
    """Each query includes tenant and user ownership predicates."""

    def __init__(self, session_factory: sessionmaker) -> None:
        self.session_factory = session_factory

    def create(self, item: CredentialVaultItem) -> None:
        if not item.id or item.tenant_id <= 0 or not item.user_id:
            raise ValueError("credential vault item identity is required")
        try:
            with self.session_factory.begin() as session:
                session.execute(insert(credential_vault_items).values(**_values(item)))
        except IntegrityError as exc:
            if _unique_violation(exc):
                raise CredentialVaultConflict("saved credential conflicts with an existing login") from exc
            raise CredentialVaultRepositoryError("create credential vault item") from exc
        except Exception as exc:
            raise CredentialVaultRepositoryError("create credential vault item") from exc

    def get(self, tenant_id: int, user_id: str, item_id: str) -> CredentialVaultItem | None:
        statement = select(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.id == item_id,
            credential_vault_items.c.deleted_at.is_(None),
        )
        return self._first(statement, "get credential vault item")

    def find_by_site_username(self, tenant_id: int, user_id: str, site: str, username: str) -> CredentialVaultItem | None:
        statement = select(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.site == site,
            credential_vault_items.c.username == username,
            credential_vault_items.c.deleted_at.is_(None),
        )
        return self._first(statement, "find credential vault item")

    def list(self, tenant_id: int, user_id: str, site: str = "") -> list[CredentialVaultItem]:
        statement = select(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.deleted_at.is_(None),
        )
        if site:
            statement = statement.where(credential_vault_items.c.site == site)
        statement = statement.order_by(credential_vault_items.c.site.asc(), credential_vault_items.c.username.asc())
        try:
            with self.session_factory() as session:
                return [_item(row) for row in session.execute(statement).mappings()]
        except Exception as exc:
            raise CredentialVaultRepositoryError("list credential vault items") from exc

    def count(self, tenant_id: int, user_id: str) -> int:
        statement = select(func.count()).select_from(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.deleted_at.is_(None),
        )
        try:
            with self.session_factory() as session:
                return int(session.scalar(statement) or 0)
        except Exception as exc:
            raise CredentialVaultRepositoryError("count credential vault items") from exc

    def update(self, item: CredentialVaultItem) -> None:
        statement = update(credential_vault_items).where(
            credential_vault_items.c.tenant_id == item.tenant_id,
            credential_vault_items.c.user_id == item.user_id,
            credential_vault_items.c.id == item.id,
            credential_vault_items.c.deleted_at.is_(None),
        ).values(
            title=item.title,
            domains=item.domains,
            username=item.username,
            secret_ciphertext=item.secret_ciphertext,
            updated_at=item.updated_at,
        )
        try:
            with self.session_factory.begin() as session:
                result = session.execute(statement)
                if not result.rowcount:
                    raise CredentialVaultNotFound("saved credential not found")
        except CredentialVaultConflict:
            raise
        except IntegrityError as exc:
            if _unique_violation(exc):
                raise CredentialVaultConflict("saved credential conflicts with an existing login") from exc
            raise CredentialVaultRepositoryError("update credential vault item") from exc
        except CredentialVaultNotFound:
            raise
        except Exception as exc:
            raise CredentialVaultRepositoryError("update credential vault item") from exc

    def delete(self, tenant_id: int, user_id: str, item_id: str) -> bool:
        statement = update(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.id == item_id,
            credential_vault_items.c.deleted_at.is_(None),
        ).values(deleted_at=datetime.now(timezone.utc))
        try:
            with self.session_factory.begin() as session:
                return bool(session.execute(statement).rowcount)
        except Exception as exc:
            raise CredentialVaultRepositoryError("delete credential vault item") from exc

    def touch(self, tenant_id: int, user_id: str, item_id: str, at: datetime) -> None:
        statement = update(credential_vault_items).where(
            credential_vault_items.c.tenant_id == tenant_id,
            credential_vault_items.c.user_id == user_id,
            credential_vault_items.c.id == item_id,
            credential_vault_items.c.deleted_at.is_(None),
        ).values(last_used_at=at)
        try:
            with self.session_factory.begin() as session:
                session.execute(statement)
        except Exception as exc:
            raise CredentialVaultRepositoryError("touch credential vault item") from exc

    def _first(self, statement: Any, operation: str) -> CredentialVaultItem | None:
        try:
            with self.session_factory() as session:
                row = session.execute(statement).mappings().first()
                return _item(row) if row is not None else None
        except Exception as exc:
            raise CredentialVaultRepositoryError(operation) from exc


def _values(item: CredentialVaultItem) -> dict[str, Any]:
    return {
        "id": item.id,
        "tenant_id": item.tenant_id,
        "user_id": item.user_id,
        "kind": item.kind,
        "title": item.title,
        "site": item.site,
        "domains": item.domains,
        "username": item.username,
        "secret_ciphertext": item.secret_ciphertext,
        "last_used_at": item.last_used_at,
        "created_at": item.created_at,
        "updated_at": item.updated_at,
        "deleted_at": item.deleted_at,
    }


def _item(row: Any) -> CredentialVaultItem:
    domains = row["domains"]
    if isinstance(domains, str):
        import json

        domains = json.loads(domains)
    return CredentialVaultItem(
        id=row["id"], tenant_id=row["tenant_id"], user_id=row["user_id"], kind=row["kind"],
        title=row["title"], site=row["site"], domains=list(domains or []), username=row["username"],
        secret_ciphertext=row["secret_ciphertext"], created_at=_aware(row["created_at"]),
        updated_at=_aware(row["updated_at"]), last_used_at=_aware(row["last_used_at"]),
        deleted_at=_aware(row["deleted_at"]),
    )


def _unique_violation(error: BaseException) -> bool:
    message = str(error).lower()
    return "duplicate" in message or "unique constraint" in message or "unique violation" in message


def _aware(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value
