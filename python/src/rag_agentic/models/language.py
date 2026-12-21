"""Locale names used in model prompts, ported from Go LanguageLocaleName."""

from __future__ import annotations

_LANGUAGE_NAMES = {
    "zh-CN": "Chinese (Simplified)",
    "zh": "Chinese (Simplified)",
    "zh-Hans": "Chinese (Simplified)",
    "zh-TW": "Chinese (Traditional)",
    "zh-HK": "Chinese (Traditional)",
    "zh-Hant": "Chinese (Traditional)",
    "en-US": "English",
    "en": "English",
    "en-GB": "English",
    "vi-VN": "Vietnamese",
    "vi": "Vietnamese",
    "ko-KR": "Korean",
    "ko": "Korean",
    "ja-JP": "Japanese",
    "ja": "Japanese",
    "ru-RU": "Russian",
    "ru": "Russian",
    "fr-FR": "French",
    "fr": "French",
    "de-DE": "German",
    "de": "German",
    "es-ES": "Spanish",
    "es": "Spanish",
    "pt-BR": "Portuguese",
    "pt": "Portuguese",
}


def language_locale_name(locale: str) -> str:
    """Map a known locale to Go's human-readable prompt language name."""
    return _LANGUAGE_NAMES.get(locale, locale)


__all__ = ["language_locale_name"]
