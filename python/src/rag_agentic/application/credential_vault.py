"""Encrypted per-user saved-login service mirroring the Go credential vault."""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from rag_agentic.application.credential_handles import CredentialOwner
from rag_agentic.application.repository.credential_vault import (
    CredentialVaultConflict,
    CredentialVaultNotFound,
)
from rag_agentic.models.credential_vault import (
    CREDENTIAL_KIND_LOGIN,
    CREDENTIAL_VAULT_MAX_ITEMS,
    CREDENTIAL_VAULT_MAX_TITLE_LEN,
    CredentialVaultItem,
)
from rag_agentic.models.secure_form import (
    SECURE_FORM_MAX_VALUE_BYTES,
    SECURE_FORM_MAX_USERNAME_LEN,
    normalize_domains,
    normalize_host,
)


class CredentialVaultUnavailable(RuntimeError):
    pass


class CredentialVaultBadRequest(ValueError):
    pass


class CredentialVaultConflictError(RuntimeError):
    pass


class CredentialVaultItemNotFound(LookupError):
    pass


class CredentialSecretUnavailable(RuntimeError):
    pass


class CredentialVaultRepository(Protocol):
    def create(self, item: CredentialVaultItem) -> None: ...
    def get(self, tenant_id: int, user_id: str, item_id: str) -> CredentialVaultItem | None: ...
    def find_by_site_username(self, tenant_id: int, user_id: str, site: str, username: str) -> CredentialVaultItem | None: ...
    def list(self, tenant_id: int, user_id: str, site: str = "") -> list[CredentialVaultItem]: ...
    def count(self, tenant_id: int, user_id: str) -> int: ...
    def update(self, item: CredentialVaultItem) -> None: ...
    def delete(self, tenant_id: int, user_id: str, item_id: str) -> bool: ...
    def touch(self, tenant_id: int, user_id: str, item_id: str, at: datetime) -> None: ...


@dataclass
class LoginInput:
    site: str
    username: str
    password: str
    domains: list[str] | None = None
    title: str = ""


@dataclass
class LoginPatch:
    title: str | None = None
    domains: list[str] | None = None
    username: str | None = None
    password: str | None = None


class CredentialVaultService:
    """Keep plaintext passwords in memory only while sealing or using them."""

    def __init__(
        self,
        repository: CredentialVaultRepository,
        *,
        key_provider=None,
        now=None,
        max_items: int = CREDENTIAL_VAULT_MAX_ITEMS,
    ) -> None:
        if repository is None:
            raise ValueError("credential vault requires a repository")
        self.repository = repository
        self._key_provider = key_provider or _system_aes_key
        self._now = now or (lambda: datetime.now(timezone.utc))
        self.max_items = max_items

    def available(self) -> bool:
        key = self._key_provider()
        return isinstance(key, bytes) and len(key) == 32

    def list(self, owner: CredentialOwner, site: str = "") -> list[CredentialVaultItem]:
        if site:
            try:
                site = normalize_host(site)
            except ValueError as exc:
                raise CredentialVaultBadRequest(str(exc)) from exc
        return self.repository.list(owner.tenant_id, owner.user_id, site)

    def get(self, owner: CredentialOwner, item_id: str) -> CredentialVaultItem:
        item = self.repository.get(owner.tenant_id, owner.user_id, item_id.strip())
        if item is None:
            raise CredentialVaultItemNotFound("saved credential not found")
        return item

    def create(self, owner: CredentialOwner, value: LoginInput) -> CredentialVaultItem:
        key = self._require_key()
        site, domains, title, username = self._normalize_input(value)
        self._check_password(value.password)
        if self.repository.count(owner.tenant_id, owner.user_id) >= self.max_items:
            raise CredentialVaultBadRequest(f"at most {self.max_items} saved credentials")
        item_id = str(uuid4())
        ciphertext = _seal(item_id, owner.user_id, value.password, key)
        now = self._now()
        item = CredentialVaultItem(
            id=item_id,
            tenant_id=owner.tenant_id,
            user_id=owner.user_id,
            kind=CREDENTIAL_KIND_LOGIN,
            title=title,
            site=site,
            domains=domains,
            username=username,
            secret_ciphertext=ciphertext,
            created_at=now,
            updated_at=now,
        )
        try:
            self.repository.create(item)
        except CredentialVaultConflict as exc:
            raise CredentialVaultConflictError("a saved credential for this site and username already exists") from exc
        return item

    def upsert(
        self,
        owner: CredentialOwner,
        *,
        site: str,
        domains: list[str],
        username: str,
        password: str,
    ) -> CredentialVaultItem:
        key = self._require_key()
        try:
            normalized_site = normalize_host(site)
        except ValueError as exc:
            raise CredentialVaultBadRequest(str(exc)) from exc
        normalized_username = _normalize_username(username)
        existing = self.repository.find_by_site_username(
            owner.tenant_id, owner.user_id, normalized_site, normalized_username,
        )
        if existing is None:
            return self.create(owner, LoginInput(normalized_site, normalized_username, password, domains))
        self._check_password(password)
        existing.secret_ciphertext = _seal(existing.id, owner.user_id, password, key)
        existing.updated_at = self._now()
        try:
            self.repository.update(existing)
        except CredentialVaultConflict as exc:
            raise CredentialVaultConflictError("a saved credential for this site and username already exists") from exc
        return existing

    def update(self, owner: CredentialOwner, item_id: str, patch: LoginPatch) -> CredentialVaultItem:
        key = self._require_key()
        item = self.get(owner, item_id)
        if patch.title is not None:
            item.title = _normalize_title(patch.title, item.site)
        if patch.domains is not None:
            try:
                item.domains = normalize_domains(item.site, patch.domains)
            except ValueError as exc:
                raise CredentialVaultBadRequest(str(exc)) from exc
        if patch.username is not None:
            item.username = _normalize_username(patch.username)
        if patch.password is not None:
            self._check_password(patch.password)
            item.secret_ciphertext = _seal(item.id, owner.user_id, patch.password, key)
        item.updated_at = self._now()
        try:
            self.repository.update(item)
        except CredentialVaultConflict as exc:
            raise CredentialVaultConflictError("a saved credential for this site and username already exists") from exc
        except CredentialVaultNotFound as exc:
            raise CredentialVaultItemNotFound("saved credential not found") from exc
        return item

    def delete(self, owner: CredentialOwner, item_id: str) -> None:
        if not self.repository.delete(owner.tenant_id, owner.user_id, item_id.strip()):
            raise CredentialVaultItemNotFound("saved credential not found")

    def password(self, tenant_id: int, user_id: str, item_id: str) -> str:
        try:
            item = self.repository.get(tenant_id, user_id, item_id)
        except Exception:
            raise CredentialSecretUnavailable("saved credential is unavailable") from None
        if item is None:
            raise CredentialSecretUnavailable("saved credential is unavailable")
        key = self._key_provider()
        if key is None or not isinstance(key, bytes) or len(key) != 32:
            raise CredentialSecretUnavailable("saved credential is unavailable")
        try:
            return _open(item, key)
        except (InvalidTag, ValueError, UnicodeError, json.JSONDecodeError):
            raise CredentialSecretUnavailable("saved credential is unavailable") from None

    def touch(self, tenant_id: int, user_id: str, item_id: str) -> None:
        self.repository.touch(tenant_id, user_id, item_id, self._now())

    def _require_key(self) -> bytes:
        key = self._key_provider()
        if not isinstance(key, bytes) or len(key) != 32:
            raise CredentialVaultUnavailable("saved credentials are not enabled on this server")
        return key

    def _normalize_input(self, value: LoginInput) -> tuple[str, list[str], str, str]:
        try:
            site = normalize_host(value.site)
            domains = normalize_domains(site, value.domains or [])
        except ValueError as exc:
            raise CredentialVaultBadRequest(str(exc)) from exc
        return site, domains, _normalize_title(value.title, site), _normalize_username(value.username)

    @staticmethod
    def _check_password(password: str) -> None:
        if not password:
            raise CredentialVaultBadRequest("password is required")
        if len(password.encode("utf-8")) > SECURE_FORM_MAX_VALUE_BYTES:
            raise CredentialVaultBadRequest(f"password exceeds {SECURE_FORM_MAX_VALUE_BYTES} bytes")


def _system_aes_key() -> bytes | None:
    key = os.getenv("SYSTEM_AES_KEY", "").encode("utf-8")
    return key if len(key) == 32 else None


def _normalize_title(title: str, site: str) -> str:
    normalized = title.strip() or site
    if len(normalized) > CREDENTIAL_VAULT_MAX_TITLE_LEN:
        raise CredentialVaultBadRequest(f"title exceeds {CREDENTIAL_VAULT_MAX_TITLE_LEN} characters")
    return normalized


def _normalize_username(username: str) -> str:
    normalized = username.strip()
    if len(normalized) > SECURE_FORM_MAX_USERNAME_LEN:
        raise CredentialVaultBadRequest(f"username exceeds {SECURE_FORM_MAX_USERNAME_LEN} characters")
    return normalized


def _seal(item_id: str, user_id: str, password: str, key: bytes) -> str:
    payload = json.dumps(
        {"item_id": item_id, "user_id": user_id, "password": password},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    nonce = os.urandom(12)
    combined = nonce + AESGCM(key).encrypt(nonce, payload, None)
    return "enc:v1:" + base64.urlsafe_b64encode(combined).decode("ascii").rstrip("=")


def _open(item: CredentialVaultItem, key: bytes) -> str:
    value = item.secret_ciphertext
    if not value.startswith("enc:v1:"):
        raise ValueError("credential is not encrypted")
    encoded = value.removeprefix("enc:v1:")
    combined = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    if len(combined) < 28:
        raise ValueError("invalid encrypted credential")
    raw = AESGCM(key).decrypt(combined[:12], combined[12:], None)
    sealed = json.loads(raw.decode("utf-8"))
    if sealed.get("item_id") != item.id or sealed.get("user_id") != item.user_id or not isinstance(sealed.get("password"), str):
        raise ValueError("credential seal identity mismatch")
    return sealed["password"]
