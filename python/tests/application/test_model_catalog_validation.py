import json

import pytest

from rag_agentic.application.model_catalog_validation import (
    InvalidModelCatalogOverlayError,
    MAX_CATALOG_OVERLAY_BYTES,
    validate_console_catalog_overlay,
)


def test_console_overlay_normalizes_provider_ids_and_ignores_comment():
    result = validate_console_catalog_overlay(
        '{"_comment":"example","providers":{" OpenAI ":'
        '{"description":"$20 <plan>","models":[{"id":"gpt-5"}]}}}'
    )

    assert result == (
        b'{"providers":{"openai":{"description":"$20 \\u003cplan\\u003e",'
        b'"models":[{"id":"gpt-5"}]}}}'
    )


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("null", "object with providers"),
        ('{"providers":[]}', "providers must be an object"),
        ('{"providers":{"  ":{}}}', "invalid or duplicate provider"),
        ('{"providers":{"OpenAI":{},"openai":{}}}', "invalid or duplicate provider"),
        ('{"providers":{"openai":{"API":"bad"}}}', "lowercase"),
        ('{"providers":{"openai":{"api_key":"secret"}}}', "api_key must be managed"),
        ('{"providers":{"openai":{"headers":{}}}}', "headers must be managed"),
        ('{"providers":{"openai":{"base_url":"https://x"}}}', "base_url must be managed"),
        ('{"providers":{"openai":{"base_urls":{}}}}', "base_urls must be managed"),
        ('{"providers":{"openai":{"url_patterns":[]}}}', "url_patterns must be managed"),
        ('{"providers":{"openai":{"auth":"none"}}}', "auth must be managed"),
        ('{"providers":{"openai":{"icon":"icons/provider.svg"}}}', "inline SVG"),
        ('{"providers":{"openai":{"name":"one","name":"two"}}}', "duplicate"),
        ('{"providers":{"openai":{"models":[{"id":"x","id":"y"}]}}}', "duplicate"),
        ('{"providers":{} } {"extra":true}', "invalid catalog JSON"),
    ],
)
def test_console_overlay_rejects_invalid_or_deployment_owned_fields(raw, message):
    with pytest.raises(InvalidModelCatalogOverlayError, match=message):
        validate_console_catalog_overlay(raw)


def test_console_overlay_requires_inline_svg_but_accepts_empty_or_null_icons():
    result = validate_console_catalog_overlay(
        '{"providers":{"empty":{"icon":""},"null":{"icon":null},'
        '"svg":{"icon":"  <svg viewBox=\\"0 0 1 1\\"></svg>"}}}'
    )
    decoded = json.loads(result)
    assert decoded["providers"]["empty"]["icon"] == ""
    assert decoded["providers"]["null"]["icon"] is None
    assert decoded["providers"]["svg"]["icon"].lstrip().startswith("<svg")


def test_console_overlay_rejects_documents_over_one_mib():
    oversized = b'{"providers":{},"padding":"' + b"x" * MAX_CATALOG_OVERLAY_BYTES + b'"}'
    with pytest.raises(InvalidModelCatalogOverlayError, match="exceeds 1 MiB"):
        validate_console_catalog_overlay(oversized)
