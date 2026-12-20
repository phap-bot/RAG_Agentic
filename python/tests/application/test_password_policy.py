import pytest

from rag_agentic.application.password_policy import (
    COMPLEX_PASSWORD_ENV_NAME,
    COMPLEX_PASSWORD_SETTING_KEY,
    ComplexPasswordPolicyError,
    PasswordPolicyError,
    resolve_complex_password_enabled,
    validate_password_policy,
)


@pytest.mark.parametrize(
    "password",
    ["password", "Ab1defg", "Ä1234567", "Password١"],
)
def test_simple_policy_rejects_short_or_missing_ascii_classes(password):
    with pytest.raises(PasswordPolicyError):
        validate_password_policy(password, False)


def test_simple_policy_accepts_eight_to_thirty_two_characters_with_ascii_letter_and_digit():
    validate_password_policy("password1", False)
    validate_password_policy("Abcdefg1" + "x" * 24, False)
    with pytest.raises(PasswordPolicyError):
        validate_password_policy("Abcdefg1" + "x" * 25, False)


@pytest.mark.parametrize(
    "password",
    ["NewSecure9", "newsecure9!", "NEWSECURE9!", "Password١!"],
)
def test_complex_policy_requires_ascii_upper_lower_digit_and_whitelisted_special(
    password,
):
    with pytest.raises(ComplexPasswordPolicyError):
        validate_password_policy(password, True)


def test_complex_policy_accepts_documented_classes():
    validate_password_policy("NewSecure9!", True)


def test_complex_password_setting_uses_go_key_and_env_name(monkeypatch):
    class Settings:
        call = None

        def get_bool(self, key, env_name, default):
            self.call = (key, env_name, default)
            return True

    settings = Settings()
    assert resolve_complex_password_enabled(True, settings) is True
    assert settings.call == (
        COMPLEX_PASSWORD_SETTING_KEY,
        COMPLEX_PASSWORD_ENV_NAME,
        True,
    )
    assert resolve_complex_password_enabled(False) is False
    monkeypatch.setenv(COMPLEX_PASSWORD_ENV_NAME, "TRUE")
    assert resolve_complex_password_enabled(False) is True
    monkeypatch.setenv(COMPLEX_PASSWORD_ENV_NAME, "false")
    assert resolve_complex_password_enabled(True) is False
