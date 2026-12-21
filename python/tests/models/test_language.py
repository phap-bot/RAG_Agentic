import pytest

from rag_agentic.models.language import language_locale_name


@pytest.mark.parametrize(
    ("locale", "expected"),
    [
        ("zh-CN", "Chinese (Simplified)"),
        ("zh", "Chinese (Simplified)"),
        ("zh-Hans", "Chinese (Simplified)"),
        ("zh-TW", "Chinese (Traditional)"),
        ("zh-HK", "Chinese (Traditional)"),
        ("zh-Hant", "Chinese (Traditional)"),
        ("en-US", "English"),
        ("en", "English"),
        ("en-GB", "English"),
        ("vi-VN", "Vietnamese"),
        ("vi", "Vietnamese"),
        ("ko-KR", "Korean"),
        ("ko", "Korean"),
        ("ja-JP", "Japanese"),
        ("ja", "Japanese"),
        ("ru-RU", "Russian"),
        ("ru", "Russian"),
        ("fr-FR", "French"),
        ("fr", "French"),
        ("de-DE", "German"),
        ("de", "German"),
        ("es-ES", "Spanish"),
        ("es", "Spanish"),
        ("pt-BR", "Portuguese"),
        ("pt", "Portuguese"),
        ("xx-YY", "xx-YY"),
        ("", ""),
    ],
)
def test_language_locale_name_matches_go_mapping(locale, expected):
    assert language_locale_name(locale) == expected
