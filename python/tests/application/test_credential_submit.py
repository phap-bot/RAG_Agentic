import unittest
from uuid import uuid4

import fakeredis

from rag_agentic.agent.prompt_broker import PromptResolution
from rag_agentic.application.credential_handles import (
    CredentialHandleStore,
    CredentialOwner,
    SecretHandleNotFound,
)
from rag_agentic.application.credential_submit import (
    ACTION_DECLINE,
    ACTION_SUBMIT,
    CHOICE_SAVE,
    CHOICE_SAVED,
    CHOICE_USE_ONCE,
    CredentialSubmissionError,
    CredentialSubmissionFailure,
    CredentialSubmitRequest,
    CredentialSubmitter,
    PromptAlreadyClosed,
    PromptNotFound,
    PromptOwnerMismatch,
    SavedCredential,
)
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_ANSWERED, PROMPT_KIND_SECURE_FORM, PROMPT_PENDING
from rag_agentic.models.secure_form import SecureFormExtraField, SecureFormPromptRequest

AES_KEY = b"0123456789abcdef0123456789abcdef"


class FakeVault:
    def __init__(self):
        self.items = {}
        self.passwords = {}
        self.saved_values = []
        self.touched = []

    def upsert(self, owner, *, site, domains, username, password):
        self.saved_values.append(password)
        item_id = "vault-1"
        item = SavedCredential(item_id, site, list(domains), username)
        self.items[item_id] = item
        self.passwords[(owner.tenant_id, owner.user_id, item_id)] = password
        return item

    def get(self, owner, item_id):
        return self.items[item_id]

    def password(self, tenant_id, user_id, item_id):
        return self.passwords[(tenant_id, user_id, item_id)]

    def touch(self, tenant_id, user_id, item_id):
        self.touched.append((tenant_id, user_id, item_id))


class FakeGate:
    def __init__(self, prompt):
        self.prompt = prompt
        self.resolutions = []
        self.error = None

    def secure_form_prompt(self, prompt_id):
        return self.prompt if prompt_id == self.prompt.id else None

    def resolve_secure_form(self, request):
        if self.error:
            raise self.error
        self.resolutions.append(request)
        self.prompt.status = PROMPT_ANSWERED
        self.prompt.response = request.response
        return PromptResolution(self.prompt)


class CredentialSubmitterTests(unittest.TestCase):
    def setUp(self):
        form = SecureFormPromptRequest(
            "Sign in", "github.com", kind="login", domains=["sso.github.com"],
            extra=[SecureFormExtraField("otp", "one_time_code")],
        )
        form.validate()
        self.owner = CredentialOwner(7, "web_user:u1")
        self.prompt = AgentPrompt(
            id=str(uuid4()), tenant_id=7, user_id="web_user:u1", session_id="session-1",
            kind=PROMPT_KIND_SECURE_FORM, request=form.to_wire(), status=PROMPT_PENDING,
        )
        self.gate = FakeGate(self.prompt)
        self.vault = FakeVault()
        self.redis = fakeredis.FakeRedis(decode_responses=True)
        self.handles = CredentialHandleStore(self.redis, self.vault, namespace="submit", key_provider=lambda: AES_KEY)
        self.submitter = CredentialSubmitter(self.gate, self.vault, self.handles)

    def test_use_once_stores_secrets_behind_handle_only(self):
        result = self.submitter.submit(self.owner, CredentialSubmitRequest(
            self.prompt.id, ACTION_SUBMIT, CHOICE_USE_ONCE,
            values={"username": " alice ", "password": "password-value", "otp": "otp-value"},
        ))
        response = self.gate.resolutions[0].response
        self.assertEqual(["username", "password", "otp"], response["fields"])
        self.assertEqual("alice", response["username"])
        self.assertNotIn("password-value", str(response))
        self.assertNotIn("otp-value", str(response))
        self.assertIsNotNone(result.resolution)
        secret = self.handles.resolve(7, "web_user:u1", "session-1", response["handle"])
        self.assertEqual("password-value", secret.fields[1].value)
        self.assertEqual("otp-value", secret.fields[2].value)

    def test_save_then_saved_uses_vault_password_lazily(self):
        saved = self.submitter.submit(self.owner, CredentialSubmitRequest(
            self.prompt.id, ACTION_SUBMIT, CHOICE_SAVE,
            values={"username": "alice", "password": "vault-password", "otp": "123456"},
        ))
        self.assertTrue(self.gate.resolutions[0].response["saved"])
        self.assertNotIn("vault-password", str(self.gate.resolutions[0].response))
        self.assertEqual("vault-password", self.vault.saved_values[0])
        self.assertIsNotNone(saved.resolution)

        self.prompt.status = PROMPT_PENDING
        self.gate.resolutions.clear()
        result = self.submitter.submit(self.owner, CredentialSubmitRequest(
            self.prompt.id, ACTION_SUBMIT, CHOICE_SAVED, vault_item_id="vault-1", values={"otp": "654321"},
        ))
        handle = self.gate.resolutions[0].response["handle"]
        self.assertEqual(["github.com", "sso.github.com"], self.handles.resolve(7, "web_user:u1", "session-1", handle).domains)
        self.assertEqual("vault-password", self.handles.resolve(7, "web_user:u1", "session-1", handle).fields[1].value)
        self.assertEqual("alice", result.resolution.prompt.response["username"])

    def test_decline_and_owner_prompt_status_checks(self):
        self.submitter.submit(self.owner, CredentialSubmitRequest(self.prompt.id, ACTION_DECLINE))
        self.assertEqual({"declined": True}, self.gate.resolutions[0].response)
        self.assertIsNone(self.redis.get("submit:cred:handle:session-1:cred_1"))
        with self.assertRaises(PromptNotFound):
            self.submitter.submit(self.owner, CredentialSubmitRequest("missing", ACTION_DECLINE))
        with self.assertRaises(PromptOwnerMismatch):
            self.submitter.submit(CredentialOwner(7, "web_user:u2"), CredentialSubmitRequest(self.prompt.id, ACTION_DECLINE))
        self.prompt.status = PROMPT_ANSWERED
        with self.assertRaises(PromptAlreadyClosed):
            self.submitter.submit(self.owner, CredentialSubmitRequest(self.prompt.id, ACTION_DECLINE))

    def test_invalid_values_and_saved_domains_are_rejected_without_prompt_resolution(self):
        with self.assertRaisesRegex(CredentialSubmissionError, "is not part"):
            self.submitter.submit(self.owner, CredentialSubmitRequest(
                self.prompt.id, ACTION_SUBMIT, CHOICE_USE_ONCE,
                values={"username": "alice", "password": "pw", "admin": "secret"},
            ))
        self.assertEqual([], self.gate.resolutions)
        self.vault.items["vault-1"] = SavedCredential("vault-1", "github.com", ["attacker.test"], "alice")
        with self.assertRaisesRegex(CredentialSubmissionError, "not allowed"):
            self.submitter.submit(self.owner, CredentialSubmitRequest(
                self.prompt.id, ACTION_SUBMIT, CHOICE_SAVED, vault_item_id="vault-1",
            ))
        self.assertEqual([], self.gate.resolutions)

    def test_resolve_race_discards_handle_but_keeps_saved_vault_item(self):
        self.gate.error = PromptAlreadyClosed("already resolved")
        with self.assertRaises(CredentialSubmissionFailure) as raised:
            self.submitter.submit(self.owner, CredentialSubmitRequest(
                self.prompt.id, ACTION_SUBMIT, CHOICE_SAVE,
                values={"username": "alice", "password": "password-value"},
            ))
        self.assertTrue(raised.exception.saved_but_closed)
        self.assertEqual(1, len(self.vault.items))
        with self.assertRaises(SecretHandleNotFound):
            self.handles.resolve(7, "web_user:u1", "session-1", "cred_1")


if __name__ == "__main__":
    unittest.main()
