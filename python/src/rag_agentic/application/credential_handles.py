"""Short-lived, owner-bound encrypted handles for secure form values.

The Redis value format intentionally matches the Go credential handle format:
``enc:v1:`` followed by unpadded URL-safe base64 of nonce + AES-GCM ciphertext.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from rag_agentic.models.secure_form import (
    ResolvedSecret,
    SECURE_FORM_FIELD_PASSWORD,
    SecretField,
    valid_secret_handle,
)

HANDLE_TTL_SECONDS = 15 * 60
HANDLE_SEQUENCE_TTL_SECONDS = 24 * 60 * 60
ENCRYPTED_PREFIX = "enc:v1:"
SOURCE_ONCE = "once"
SOURCE_VAULT = "vault"


class SecretHandleNotFound(LookupError):
    """A handle is absent, expired, malformed or belongs to another caller."""


class CredentialUnavailable(RuntimeError):
    """The credential key or saved credential could not be used."""


class CredentialVault(Protocol):
    def password(self, tenant_id: int, user_id: str, item_id: str) -> str: ...
    def touch(self, tenant_id: int, user_id: str, item_id: str) -> None: ...


@dataclass(frozen=True)
class CredentialOwner:
    tenant_id: int
    user_id: str


@dataclass
class NewCredentialHandle:
    owner: CredentialOwner
    session_id: str
    domains: list[str]
    fields: list[SecretField]
    vault_item_id: str = ""


class CredentialHandleStore:
    """Encrypted, expiring Redis storage scoped to tenant, user and session."""

    def __init__(
        self,
        redis_client: Any,
        vault: CredentialVault,
        *,
        namespace: str | None = None,
        ttl_seconds: int = HANDLE_TTL_SECONDS,
        key_provider: Any = None,
    ) -> None:
        if redis_client is None or vault is None:
            raise ValueError("credential handles require Redis and a vault")
        if ttl_seconds <= 0:
            raise ValueError("handle TTL must be positive")
        if namespace is None:
            namespace = os.getenv("WEKNORA_REDIS_NAMESPACE", "").strip() or "weknora"
        self.redis = redis_client
        self.vault = vault
        self.prefix = namespace + ":cred:"
        self.ttl_seconds = ttl_seconds
        self._key_provider = key_provider or _system_aes_key

    def available(self) -> bool:
        key = self._key_provider()
        return isinstance(key, bytes) and len(key) == 32

    def _handle_key(self, session_id: str, handle: str) -> str:
        return f"{self.prefix}handle:{session_id}:{handle}"

    def create(self, handle: NewCredentialHandle) -> str:
        key = self._key_provider()
        if key is None:
            raise CredentialUnavailable("saved credentials are not enabled on this server")
        if not isinstance(key, bytes) or len(key) != 32:
            raise CredentialUnavailable("SYSTEM_AES_KEY must contain exactly 32 bytes")
        if not handle.session_id:
            raise ValueError("a credential handle needs a session")
        if type(handle.owner.tenant_id) is not int or not 0 <= handle.owner.tenant_id <= (1 << 64) - 1:
            raise ValueError("credential owner tenant_id must be a uint64")
        sequence_key = f"{self.prefix}seq:{handle.session_id}"
        try:
            sequence = self.redis.incr(sequence_key)
        except Exception as exc:
            raise RuntimeError("allocate credential handle") from exc
        try:
            self.redis.expire(sequence_key, HANDLE_SEQUENCE_TTL_SECONDS)
        except Exception:
            # The counter can safely live longer; it only prevents handle reuse.
            pass
        name = f"cred_{sequence}"
        source = SOURCE_VAULT if handle.vault_item_id else SOURCE_ONCE
        record = {
            "tenant_id": handle.owner.tenant_id,
            "user_id": handle.owner.user_id,
            "session_id": handle.session_id,
            "domains": list(handle.domains),
            "source": source,
            "fields": [
                {"name": item.name, "type": item.type, **({"value": item.value} if item.value else {})}
                for item in handle.fields
            ],
        }
        if handle.vault_item_id:
            record["vault_item_id"] = handle.vault_item_id
        plaintext = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ciphertext = _encrypt(plaintext, key)
        try:
            self.redis.set(self._handle_key(handle.session_id, name), ciphertext, ex=self.ttl_seconds)
        except Exception as exc:
            raise RuntimeError("store credential handle") from exc
        return name

    def resolve(self, tenant_id: int, user_id: str, session_id: str, handle: str) -> ResolvedSecret:
        record = self._load(tenant_id, user_id, session_id, handle)
        password = ""
        if record["source"] == SOURCE_VAULT:
            try:
                password = self.vault.password(tenant_id, user_id, record["vault_item_id"])
            except Exception as exc:
                raise CredentialUnavailable("saved credential is unavailable") from exc
        fields = []
        for item in record["fields"]:
            value = item.get("value", "")
            if record["source"] == SOURCE_VAULT and item["name"] == SECURE_FORM_FIELD_PASSWORD:
                value = password
            fields.append(SecretField(item["name"], item["type"], value))
        return ResolvedSecret(
            domains=list(record["domains"]), fields=fields, vault_item_id=record.get("vault_item_id", ""),
        )

    def complete(self, tenant_id: int, user_id: str, session_id: str, handle: str, vault_item_id: str = "") -> None:
        self.discard(session_id, handle)
        if vault_item_id:
            self.vault.touch(tenant_id, user_id, vault_item_id)

    def discard(self, session_id: str, handle: str) -> None:
        if not valid_secret_handle(handle) or not session_id:
            return
        try:
            self.redis.delete(self._handle_key(session_id, handle))
        except Exception as exc:
            raise RuntimeError("discard credential handle") from exc

    def _load(self, tenant_id: int, user_id: str, session_id: str, handle: str) -> dict[str, Any]:
        if not valid_secret_handle(handle) or not session_id:
            raise SecretHandleNotFound("secret handle not found or expired")
        try:
            encrypted = self.redis.get(self._handle_key(session_id, handle))
        except Exception as exc:
            raise RuntimeError("read credential handle") from exc
        if encrypted is None:
            raise SecretHandleNotFound("secret handle not found or expired")
        if isinstance(encrypted, bytes):
            encrypted = encrypted.decode("ascii", errors="ignore")
        key = self._key_provider()
        if key is None or not isinstance(key, bytes) or len(key) != 32 or not isinstance(encrypted, str) or not encrypted.startswith(ENCRYPTED_PREFIX):
            raise SecretHandleNotFound("secret handle not found or expired")
        try:
            record = json.loads(_decrypt(encrypted, key).decode("utf-8"))
        except (InvalidTag, ValueError, UnicodeError, json.JSONDecodeError):
            raise SecretHandleNotFound("secret handle not found or expired") from None
        if not isinstance(record, dict) or type(record.get("tenant_id")) is not int or (
            record.get("session_id") != session_id
            or record.get("user_id") != user_id
            or record.get("tenant_id") != tenant_id
        ):
            raise SecretHandleNotFound("secret handle not found or expired")
        if record.get("source") not in (SOURCE_ONCE, SOURCE_VAULT):
            raise SecretHandleNotFound("secret handle not found or expired")
        fields = record.get("fields")
        domains = record.get("domains")
        if (
            not isinstance(fields, list)
            or any(
                not isinstance(item, dict)
                or not isinstance(item.get("name"), str)
                or not isinstance(item.get("type"), str)
                or not isinstance(item.get("value", ""), str)
                for item in fields
            )
            or not isinstance(domains, list)
            or any(not isinstance(domain, str) for domain in domains)
            or not isinstance(record.get("user_id"), str)
            or record["source"] == SOURCE_VAULT and not isinstance(record.get("vault_item_id"), str)
        ):
            raise SecretHandleNotFound("secret handle not found or expired")
        return record


def _system_aes_key() -> bytes | None:
    key = os.getenv("SYSTEM_AES_KEY", "").encode("utf-8")
    return key if len(key) == 32 else None


def _encrypt(plaintext: bytes, key: bytes) -> str:
    if len(key) != 32:
        raise CredentialUnavailable("SYSTEM_AES_KEY must contain exactly 32 bytes")
    nonce = os.urandom(12)
    encrypted = AESGCM(key).encrypt(nonce, plaintext, None)
    encoded = base64.urlsafe_b64encode(nonce + encrypted).decode("ascii").rstrip("=")
    return ENCRYPTED_PREFIX + encoded


def _decrypt(value: str, key: bytes) -> bytes:
    if len(key) != 32:
        raise ValueError("invalid AES key")
    encoded = value.removeprefix(ENCRYPTED_PREFIX)
    payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    if len(payload) < 12 + 16:
        raise ValueError("invalid encrypted credential")
    return AESGCM(key).decrypt(payload[:12], payload[12:], None)
