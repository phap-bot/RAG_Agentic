import unittest

from rag_agentic.agent.secure_form_gate import SecureFormAnswer
from rag_agentic.agent.secure_tools import (
    BrowserFillSecretTool,
    RequestSecureFormTool,
    SecureToolContext,
    bind_secure_form_tools,
    secure_form_tool_definitions,
)
from rag_agentic.application.credential_handles import CredentialUnavailable, SecretHandleNotFound
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_KIND_SECURE_FORM
from rag_agentic.models.secure_form import (
    SECRET_FILL_FILLED,
    SecretField,
    SecretFillResult,
    SecureFormPromptResponse,
    ResolvedSecret,
)


class FakeAsker:
    def __init__(self, answer=None):
        self.answer = answer or SecureFormAnswer(answered=True, response=SecureFormPromptResponse(
            handle="cred_2", fields=["username", "password"], username="alice", saved=False,
        ))
        self.request = None
        self.resumed = None

    def request_secure_form(self, request):
        self.request = request
        return self.answer

    def resume_secure_form(self, prompt, emit=None):
        self.resumed = prompt
        return self.answer


class FakeHandles:
    def __init__(self, secret=None, error=None):
        self.secret = secret or ResolvedSecret(
            domains=["github.com", "sso.github.com"],
            fields=[SecretField("username", "text", "alice"), SecretField("password", "password", "secret-value")],
            vault_item_id="vault-1",
        )
        self.error = error
        self.completed = []

    def resolve(self, *args):
        if self.error:
            raise self.error
        return self.secret

    def complete(self, *args):
        self.completed.append(args)


class FakeBrowser:
    def __init__(self, result=None):
        self.result = result or SecretFillResult({"username": SECRET_FILL_FILLED, "password": SECRET_FILL_FILLED})
        self.page = "https://github.com/login?next=home"
        self.request = None
        self.session = None

    def current_page(self, session_id):
        return self.page

    def fill_secret(self, session_id, request):
        self.session, self.request = session_id, request
        return self.result


class SecureToolTests(unittest.TestCase):
    def setUp(self):
        self.context = SecureToolContext(
            tenant_id=7, user_id="web_user:u1", session_id="session-1", attended=True,
            emit=lambda _event: None,
        )

    def test_request_secure_form_uses_browser_origin_and_returns_handle_only(self):
        asker, browser = FakeAsker(), FakeBrowser()
        tool = RequestSecureFormTool(asker, browser)
        result = tool.execute({"title": "Log in", "site": "github.com", "kind": "login"}, self.context)
        self.assertTrue(result.success)
        self.assertEqual("https://github.com", asker.request.form.observed_origin)
        self.assertIn("cred_2", result.output)
        self.assertNotIn("secret-value", str(result.to_wire()))

    def test_request_secure_form_unattended_does_not_call_asker(self):
        asker = FakeAsker()
        context = SecureToolContext(7, "u1", "s1")
        result = RequestSecureFormTool(asker, None).execute(
            {"title": "Log in", "site": "github.com", "kind": "login"}, context,
        )
        self.assertTrue(result.success)
        self.assertIsNone(asker.request)

    def test_request_secure_form_resume_uses_prompt_without_new_prompt(self):
        asker = FakeAsker()
        prompt = AgentPrompt(kind=PROMPT_KIND_SECURE_FORM)
        self.context.answered_prompt = prompt
        result = RequestSecureFormTool(asker, None).execute(
            {"title": "Log in", "site": "github.com", "kind": "login"}, self.context,
        )
        self.assertTrue(result.success)
        self.assertIs(prompt, asker.resumed)
        self.assertIsNone(asker.request)

    def test_fill_secret_normalizes_refs_clears_values_and_consumes_only_when_all_filled(self):
        handles, browser = FakeHandles(), FakeBrowser()
        result = BrowserFillSecretTool(handles, browser).execute(
            {"handle": " cred_1 ", "targets": {"username": "e2", "password": "@e3"}}, self.context,
        )
        self.assertTrue(result.success)
        self.assertEqual("@e2", browser.request.fields[0].ref)
        self.assertEqual(["github.com", "sso.github.com"], browser.request.domains)
        self.assertEqual("", browser.request.fields[0].value)
        self.assertEqual("", handles.secret.fields[1].value)
        self.assertEqual(1, len(handles.completed))
        self.assertNotIn("secret-value", str(result.to_wire()))

    def test_partial_fill_does_not_consume_handle(self):
        handles = FakeHandles()
        browser = FakeBrowser(SecretFillResult({"username": SECRET_FILL_FILLED}))
        result = BrowserFillSecretTool(handles, browser).execute(
            {"handle": "cred_1", "targets": {"username": "e2", "password": "e3"}}, self.context,
        )
        self.assertTrue(result.success)
        self.assertEqual([], handles.completed)

    def test_expired_and_unavailable_handles_return_uniform_status(self):
        for error, status in ((SecretHandleNotFound(), "handle_expired"), (CredentialUnavailable(), "credential_unavailable")):
            with self.subTest(status=status):
                browser = FakeBrowser()
                result = BrowserFillSecretTool(FakeHandles(error=error), browser).execute(
                    {"handle": "cred_1", "targets": {"password": "e3"}}, self.context,
                )
                self.assertTrue(result.success)
                self.assertEqual(status, result.data["fields"]["password"])
                self.assertIsNone(browser.request)

    def test_unknown_field_fails_before_browser_fill(self):
        browser = FakeBrowser()
        result = BrowserFillSecretTool(FakeHandles(), browser).execute(
            {"handle": "cred_1", "targets": {"token": "e3"}}, self.context,
        )
        self.assertFalse(result.success)
        self.assertIsNone(browser.request)

    def test_tool_definitions_and_round_runner_bindings(self):
        definitions = secure_form_tool_definitions()
        self.assertEqual(["request_secure_form", "browser_fill_secret"], [item.function.name for item in definitions])
        self.assertEqual(["title", "site"], definitions[0].function.parameters["required"])
        self.assertEqual(["handle", "targets"], definitions[1].function.parameters["required"])

        asker, browser, handles = FakeAsker(), FakeBrowser(), FakeHandles()
        handlers = bind_secure_form_tools(asker, handles, browser, self.context)
        result = handlers["request_secure_form"]({"title": "Log in", "site": "github.com", "kind": "login"})
        self.assertTrue(result.success)
        self.assertEqual("https://github.com", asker.request.form.observed_origin)
        filled = handlers["browser_fill_secret"]({
            "handle": "cred_1", "targets": {"username": "e2", "password": "e3"},
        })
        self.assertTrue(filled.success)
        self.assertEqual(1, len(handles.completed))


if __name__ == "__main__":
    unittest.main()
