import tempfile
import unittest
from pathlib import Path

import fakeredis
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.agent.prompt_broker import PromptResolution
from rag_agentic.application.credential_handles import CredentialHandleStore, CredentialOwner
from rag_agentic.application.credential_submit import ACTION_SUBMIT, CHOICE_SAVE, CredentialSubmitRequest, CredentialSubmitter
from rag_agentic.application.credential_vault import (
    CredentialSecretUnavailable,
    CredentialVaultBadRequest,
    CredentialVaultConflictError,
    CredentialVaultItemNotFound,
    CredentialVaultService,
    CredentialVaultUnavailable,
    LoginInput,
    LoginPatch,
)
from rag_agentic.application.repository.agent_prompt import metadata
from rag_agentic.application.repository.credential_vault import SQLCredentialVaultRepository
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_ANSWERED, PROMPT_KIND_SECURE_FORM, PROMPT_PENDING
from rag_agentic.models.secure_form import SecureFormPromptRequest

AES_KEY = b"0123456789abcdef0123456789abcdef"
OWNER = CredentialOwner(7, "web_user:u1")


class CredentialVaultTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = create_engine(f"sqlite:///{Path(self.temp_dir.name) / 'credential-vault.db'}")
        with self.engine.begin() as connection:
            metadata.create_all(connection)
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)
        self.repo = SQLCredentialVaultRepository(self.sessions)
        self.service = CredentialVaultService(self.repo, key_provider=lambda: AES_KEY)

    def tearDown(self):
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_ciphertext_is_bound_to_owner_and_row_and_not_serialized(self):
        item = self.service.create(OWNER, LoginInput(
            site="GitHub.com", username=" alice ", password="very-secret",
            domains=["sso.github.com"],
        ))
        self.assertEqual("github.com", item.site)
        self.assertEqual("alice", item.username)
        self.assertEqual(["github.com", "sso.github.com"], item.domains)
        self.assertTrue(item.secret_ciphertext.startswith("enc:v1:"))
        self.assertNotIn("very-secret", item.secret_ciphertext)
        self.assertNotIn("secret_ciphertext", item.to_wire())
        self.assertNotIn("very-secret", repr(item))
        self.assertEqual("very-secret", self.service.password(7, "web_user:u1", item.id))
        with self.assertRaises(CredentialSecretUnavailable):
            self.service.password(7, "web_user:u2", item.id)

        other = self.service.create(CredentialOwner(7, "web_user:u2"), LoginInput("github.com", "alice", "other"))
        copied = self.repo.get(7, "web_user:u2", other.id)
        copied.secret_ciphertext = item.secret_ciphertext
        self.repo.update(copied)
        with self.assertRaises(CredentialSecretUnavailable):
            self.service.password(7, "web_user:u2", other.id)

    def test_owner_scoped_crud_upsert_and_domain_normalization(self):
        first = self.service.create(OWNER, LoginInput("example.com", "alice", "old", ["login.example.com"], "Work"))
        updated = self.service.upsert(
            OWNER, site="EXAMPLE.COM", domains=["new.example.com"], username="alice", password="new",
        )
        self.assertEqual(first.id, updated.id)
        self.assertEqual(["example.com", "login.example.com"], updated.domains)
        self.assertEqual("new", self.service.password(7, "web_user:u1", updated.id))
        self.assertEqual([updated], self.service.list(OWNER, "example.com"))
        self.assertEqual([], self.service.list(CredentialOwner(7, "web_user:u2")))

        self.service.touch(7, "web_user:u1", updated.id)
        self.assertIsNotNone(self.service.get(OWNER, updated.id).last_used_at)
        changed = self.service.update(OWNER, updated.id, LoginPatch(
            title="Personal", domains=["example.com", "auth.example.com"], password="rotated",
        ))
        self.assertEqual("Personal", changed.title)
        self.assertEqual(["example.com", "auth.example.com"], changed.domains)
        self.assertEqual("rotated", self.service.password(7, "web_user:u1", changed.id))
        self.assertIsNotNone(changed.last_used_at)

        self.service.delete(OWNER, changed.id)
        self.assertEqual([], self.service.list(OWNER))
        with self.assertRaises(CredentialVaultItemNotFound):
            self.service.get(OWNER, changed.id)
        recreated = self.service.create(OWNER, LoginInput("example.com", "alice", "again"))
        self.assertNotEqual(changed.id, recreated.id)

    def test_repository_enforces_partial_uniqueness_and_counts_live_rows(self):
        item = self.service.create(OWNER, LoginInput("a.example", "alice", "p"))
        with self.assertRaises(CredentialVaultConflictError):
            self.service.create(OWNER, LoginInput("a.example", "alice", "other"))
        self.assertEqual(1, self.repo.count(OWNER.tenant_id, OWNER.user_id))
        self.assertIsNotNone(self.repo.find_by_site_username(7, "web_user:u1", "a.example", "alice"))
        self.assertTrue(self.repo.delete(7, "web_user:u1", item.id))
        self.assertEqual(0, self.repo.count(OWNER.tenant_id, OWNER.user_id))

    def test_secure_form_save_wires_submission_handles_to_encrypted_vault(self):
        form = SecureFormPromptRequest("Sign in", "github.com", kind="login")
        form.validate()
        prompt = AgentPrompt(
            id="prompt-1", tenant_id=OWNER.tenant_id, user_id=OWNER.user_id,
            session_id="session-1", kind=PROMPT_KIND_SECURE_FORM,
            request=form.to_wire(), status=PROMPT_PENDING,
        )

        class Gate:
            def secure_form_prompt(self, prompt_id):
                return prompt if prompt_id == prompt.id else None

            def resolve_secure_form(self, request):
                prompt.status = PROMPT_ANSWERED
                prompt.response = request.response
                return PromptResolution(prompt)

        handles = CredentialHandleStore(
            fakeredis.FakeRedis(decode_responses=True), self.service,
            namespace="integration", key_provider=lambda: AES_KEY,
        )
        submitter = CredentialSubmitter(Gate(), self.service, handles)
        submitted = submitter.submit(OWNER, CredentialSubmitRequest(
            prompt.id, ACTION_SUBMIT, CHOICE_SAVE,
            values={"username": "alice", "password": "vault-secret"},
        ))
        self.assertTrue(submitted.resolution.prompt.response["saved"])
        handle = submitted.resolution.prompt.response["handle"]
        resolved = handles.resolve(OWNER.tenant_id, OWNER.user_id, prompt.session_id, handle)
        self.assertEqual(["github.com"], resolved.domains)
        self.assertEqual("alice", resolved.fields[0].value)
        self.assertEqual("vault-secret", resolved.fields[1].value)
        self.assertNotIn("vault-secret", str(prompt.response))

    def test_password_limits_key_configuration_and_safe_validation_errors(self):
        unavailable = CredentialVaultService(self.repo, key_provider=lambda: None)
        with self.assertRaises(CredentialVaultUnavailable):
            unavailable.create(OWNER, LoginInput("example.com", "alice", "pw"))
        for value in (
            LoginInput("https://example.com", "alice", "pw"),
            LoginInput("example.com", "alice", ""),
            LoginInput("example.com", "alice", "x" * 4097),
            LoginInput("example.com", "alice", "pw", title="x" * 101),
        ):
            with self.subTest(value=value), self.assertRaises(CredentialVaultBadRequest):
                self.service.create(OWNER, value)


if __name__ == "__main__":
    unittest.main()
