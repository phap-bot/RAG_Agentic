import unittest

from rag_agentic.models.secure_form import (
    SECRET_FIELD_ONE_TIME_CODE,
    SecureFormExtraField,
    SecureFormPrefill,
    SecureFormPromptRequest,
    check_same_site,
    intersect_domains,
    normalize_domains,
    normalize_host,
    valid_secret_handle,
    validate_secure_form_response,
)


class SecureFormModelTests(unittest.TestCase):
    def test_normalizes_hosts_and_private_public_suffixes(self):
        self.assertEqual("github.com", normalize_host(" GitHub.com:8443 "))
        self.assertEqual(["accounts.google.com", "google.com", "mail.google.com"], normalize_domains(
            "accounts.google.com", ["google.com", "MAIL.GOOGLE.COM", "google.com:443"],
        ))
        check_same_site("me.github.io", ["me.github.io", "api.me.github.io"])
        check_same_site("login.example.co.uk", ["login.example.co.uk", "example.co.uk"])
        with self.assertRaisesRegex(ValueError, "not part of"):
            check_same_site("me.github.io", ["me.github.io", "attacker.github.io"])
        for raw in ("https://example.com", "user@example.com", "*.example.com", "127.0.0.999"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_host(raw)

    def test_login_defaults_and_extra_fields(self):
        form = SecureFormPromptRequest("  Sign in ", "GitHub.com", kind="login", prefill=SecureFormPrefill(" alice "))
        form.validate()
        self.assertEqual("Sign in", form.title)
        self.assertEqual("github.com", form.site)
        self.assertEqual(["username", "password"], form.parts)
        self.assertTrue(form.allows_save())
        self.assertEqual(["username", "password"], form.field_names())
        self.assertEqual("text", form.field_type("username"))
        self.assertTrue(form.field_required("password"))

        one_time_code = SecureFormPromptRequest(
            "Verify", "bank.example.com", extra=[SecureFormExtraField("otp", SECRET_FIELD_ONE_TIME_CODE, required=True)],
        )
        one_time_code.validate()
        self.assertEqual(["otp"], one_time_code.field_names())
        self.assertTrue(one_time_code.field_required("otp"))
        self.assertFalse(one_time_code.allows_save())

    def test_rejects_unsafe_forms_and_limits(self):
        cases = [
            SecureFormPromptRequest("", "example.com"),
            SecureFormPromptRequest("Login", "example.com", kind="card"),
            SecureFormPromptRequest("Login", "example.com", parts=["password"]),
            SecureFormPromptRequest("Login", "example.com", kind="login", parts=["password", "password"]),
            SecureFormPromptRequest("Login", "example.com", extra=[SecureFormExtraField("password", "text")]),
            SecureFormPromptRequest("Login", "example.com", kind="login", prefill=SecureFormPrefill("alice"), parts=["password"]),
            SecureFormPromptRequest("Login", "example.com", domains=["evil.test"]),
        ]
        for form in cases:
            with self.subTest(form=form), self.assertRaises(ValueError):
                form.validate()

    def test_response_only_accepts_server_handle_and_requested_fields(self):
        question = SecureFormPromptRequest("Login", "github.com", kind="login")
        question.validate()
        request_wire = question.to_wire()
        validate_secure_form_response(request_wire, {"handle": "cred_3", "fields": ["username", "password"], "username": "alice"})
        validate_secure_form_response(request_wire, {"declined": True})
        for response in (
            {"handle": "cred_0", "fields": ["password"]},
            {"handle": "cred_3", "fields": []},
            {"handle": "cred_3", "fields": ["otp"]},
            {"handle": "cred_3", "fields": ["password"], "values": {"password": "secret"}},
            {"declined": True, "handle": "cred_3"},
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                validate_secure_form_response(request_wire, response)
        self.assertTrue(valid_secret_handle("cred_123"))
        self.assertFalse(valid_secret_handle("cred_0"))
        self.assertEqual(["github.com"], intersect_domains(["github.com", "example.com"], ["github.com"]))


if __name__ == "__main__":
    unittest.main()
