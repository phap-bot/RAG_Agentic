import unittest

import fakeredis

from rag_agentic.application.credential_handles import (
    CredentialHandleStore,
    CredentialOwner,
    CredentialUnavailable,
    NewCredentialHandle,
    SecretHandleNotFound,
    _decrypt,
)
from rag_agentic.models.secure_form import SecretField

AES_KEY = b"0123456789abcdef0123456789abcdef"


class FakeVault:
    def __init__(self):
        self.passwords = {}
        self.touched = []

    def password(self, tenant_id, user_id, item_id):
        return self.passwords[(tenant_id, user_id, item_id)]

    def touch(self, tenant_id, user_id, item_id):
        self.touched.append((tenant_id, user_id, item_id))


class CredentialHandleStoreTests(unittest.TestCase):
    def setUp(self):
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.vault = FakeVault()
        self.store = CredentialHandleStore(self.redis, self.vault, namespace="test", key_provider=lambda: AES_KEY)
        self.owner = CredentialOwner(7, "web_user:u1")

    def handle(self, **changes):
        values = {
            "owner": self.owner,
            "session_id": "session-1",
            "domains": ["github.com", "sso.github.com"],
            "fields": [SecretField("username", "text", "alice"), SecretField("password", "password", "secret-value")],
        }
        values.update(changes)
        return NewCredentialHandle(**values)

    def test_once_handle_is_encrypted_owner_bound_and_single_lifecycle(self):
        handle = self.store.create(self.handle())
        self.assertEqual("cred_1", handle)
        ciphertext = self.redis.get("test:cred:handle:session-1:cred_1")
        self.assertTrue(ciphertext.startswith("enc:v1:"))
        self.assertNotIn("secret-value", ciphertext)
        self.assertNotIn("alice", ciphertext)
        self.assertGreater(self.redis.ttl("test:cred:handle:session-1:cred_1"), 0)

        result = self.store.resolve(7, "web_user:u1", "session-1", handle)
        self.assertEqual(["github.com", "sso.github.com"], result.domains)
        self.assertEqual("secret-value", result.fields[1].value)
        self.assertNotIn("secret-value", repr(result.fields[1]))
        for wrong in ((7, "web_user:u2", "session-1"), (8, "web_user:u1", "session-1"), (7, "web_user:u1", "other-session")):
            with self.subTest(wrong=wrong), self.assertRaises(SecretHandleNotFound):
                self.store.resolve(*wrong, handle)
        with self.assertRaises(SecretHandleNotFound):
            self.store.resolve(7, "web_user:u1", "session-1", "cred_0")

        self.store.complete(7, "web_user:u1", "session-1", handle)
        self.assertIsNone(self.redis.get("test:cred:handle:session-1:cred_1"))
        with self.assertRaises(SecretHandleNotFound):
            self.store.resolve(7, "web_user:u1", "session-1", handle)

    def test_vault_password_is_loaded_at_resolve_and_touched_after_completion(self):
        self.vault.passwords[(7, "web_user:u1", "item-1")] = "vault-secret"
        handle = self.store.create(self.handle(
            vault_item_id="item-1",
            fields=[SecretField("username", "text", "alice"), SecretField("password", "password", "")],
        ))
        ciphertext = self.redis.get("test:cred:handle:session-1:cred_1")
        self.assertNotIn("vault-secret", ciphertext)
        self.assertNotIn("password\":\"", _decrypt(ciphertext, AES_KEY).decode())
        result = self.store.resolve(7, "web_user:u1", "session-1", handle)
        self.assertEqual("vault-secret", result.fields[1].value)
        self.assertEqual("item-1", result.vault_item_id)
        self.store.complete(7, "web_user:u1", "session-1", handle, "item-1")
        self.assertEqual([(7, "web_user:u1", "item-1")], self.vault.touched)

    def test_key_and_session_are_required_and_handle_sequence_is_scoped(self):
        unavailable = CredentialHandleStore(self.redis, self.vault, key_provider=lambda: None)
        with self.assertRaises(CredentialUnavailable):
            unavailable.create(self.handle())
        misconfigured = CredentialHandleStore(self.redis, self.vault, key_provider=lambda: b"short")
        with self.assertRaises(CredentialUnavailable):
            misconfigured.create(self.handle())
        with self.assertRaisesRegex(ValueError, "needs a session"):
            self.store.create(self.handle(session_id=""))
        self.assertEqual("cred_1", self.store.create(self.handle(session_id="another-session")))
        self.assertEqual("cred_1", self.store.create(self.handle()))
        self.assertEqual("cred_2", self.store.create(self.handle()))

    def test_vault_failure_is_redacted(self):
        handle = self.store.create(self.handle(vault_item_id="missing"))
        with self.assertRaises(CredentialUnavailable) as raised:
            self.store.resolve(7, "web_user:u1", "session-1", handle)
        self.assertNotIn("secret", str(raised.exception))

    def test_expired_or_tampered_handles_are_indistinguishable(self):
        handle = self.store.create(self.handle())
        key = "test:cred:handle:session-1:cred_1"
        self.redis.set(key, "enc:v1:tampered", ex=60)
        with self.assertRaises(SecretHandleNotFound):
            self.store.resolve(7, "web_user:u1", "session-1", handle)
        self.redis.expire(key, 0)
        with self.assertRaises(SecretHandleNotFound):
            self.store.resolve(7, "web_user:u1", "session-1", handle)


if __name__ == "__main__":
    unittest.main()
