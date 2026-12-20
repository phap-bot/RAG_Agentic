"""Shared password validation rules used by auth and account updates."""

from __future__ import annotations

import os
from typing import Protocol

COMPLEX_PASSWORD_SETTING_KEY = "auth.complex_password_enabled"
COMPLEX_PASSWORD_ENV_NAME = "WEKNORA_AUTH_COMPLEX_PASSWORD_ENABLED"
PASSWORD_SPECIAL_CHARACTERS = "!@#$%^&*()_+-=[]{}|;:,.<>?"


class PasswordPolicyError(ValueError):
    """A password does not satisfy the simple registration policy."""


class ComplexPasswordPolicyError(PasswordPolicyError):
    """A password does not satisfy the enabled complex policy."""


class PasswordPolicySettings(Protocol):
    def get_bool(self, key: str, env_name: str, default: bool) -> bool: ...


def validate_password_policy(password: str, complex_password_enabled: bool) -> None:
    """Match Go's 8–32 rune, ASCII class and special-character checks."""
    if not 8 <= len(password) <= 32:
        raise PasswordPolicyError(
            "password must be 8-32 characters and contain at least one letter and one number"
        )
    has_upper = any("A" <= char <= "Z" for char in password)
    has_lower = any("a" <= char <= "z" for char in password)
    has_digit = any("0" <= char <= "9" for char in password)
    has_special = any(char in PASSWORD_SPECIAL_CHARACTERS for char in password)
    if complex_password_enabled:
        if not (has_upper and has_lower and has_digit and has_special):
            raise ComplexPasswordPolicyError(
                "password must be 8-32 characters and must contain uppercase and lowercase "
                "letters, numbers, and special characters"
            )
        return
    if not (has_upper or has_lower) or not has_digit:
        raise PasswordPolicyError(
            "password must be 8-32 characters and contain at least one letter and one number"
        )


def resolve_complex_password_enabled(
    default: bool = False, settings: PasswordPolicySettings | None = None
) -> bool:
    """Resolve DB/system-setting, environment and config defaults via settings."""
    if settings is None:
        raw = os.environ.get(COMPLEX_PASSWORD_ENV_NAME, "")
        if raw in {"1", "t", "T", "true", "TRUE", "True"}:
            return True
        if raw in {"0", "f", "F", "false", "FALSE", "False"}:
            return False
        return default
    return settings.get_bool(
        COMPLEX_PASSWORD_SETTING_KEY,
        COMPLEX_PASSWORD_ENV_NAME,
        default,
    )


__all__ = [
    "COMPLEX_PASSWORD_ENV_NAME",
    "COMPLEX_PASSWORD_SETTING_KEY",
    "ComplexPasswordPolicyError",
    "PasswordPolicyError",
    "PasswordPolicySettings",
    "resolve_complex_password_enabled",
    "validate_password_policy",
]
