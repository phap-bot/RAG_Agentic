"""Persistent saved-login metadata; password ciphertext is never serialized."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


CREDENTIAL_KIND_LOGIN = "login"
CREDENTIAL_VAULT_MAX_ITEMS = 500
CREDENTIAL_VAULT_MAX_TITLE_LEN = 100


@dataclass
class CredentialVaultItem:
    id: str
    tenant_id: int
    user_id: str
    kind: str
    title: str
    site: str
    domains: list[str]
    username: str
    secret_ciphertext: str = field(repr=False)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    last_used_at: datetime | None = None
    deleted_at: datetime | None = field(default=None, repr=False)

    @staticmethod
    def table_name() -> str:
        return "credential_vault_items"

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "site": self.site,
            "domains": list(self.domains),
            "username": self.username,
        }
        if self.created_at is not None:
            wire["created_at"] = self.created_at.isoformat()
        if self.updated_at is not None:
            wire["updated_at"] = self.updated_at.isoformat()
        if self.last_used_at is not None:
            wire["last_used_at"] = self.last_used_at.isoformat()
        return wire
