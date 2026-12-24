from __future__ import annotations

import pytest

from rag_agentic.models import security
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    UnsafeOutboundURLError,
    validate_outbound_url,
)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "file:///etc/passwd",
        "gopher://example.com",
        "http://",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.1.1",
        "http://0.0.0.0",
        "http://255.255.255.255",
        "http://240.0.0.1",
        "http://198.18.0.1",
        "http://192.0.0.1",
        "http://cube.local",
        "http://[::ffff:169.254.169.254]",
        "http://[2002:a9fe:a9fe::1]",
        "http://[64:ff9b::a9fe:a9fe]",
        "http://[::169.254.169.254]",
        "http://[2001:0000:4136:e378:8000:63bf:3fff:fdd2]",
        "http://[fec0::1]",
    ],
)
def test_always_forbidden_urls_remain_blocked_with_private_opt_in(raw):
    with pytest.raises(UnsafeOutboundURLError):
        validate_outbound_url(raw, OutboundURLPolicy(allow_private=True))


@pytest.mark.parametrize(
    "raw",
    [
        "http://127.0.0.1:8080",
        "http://localhost:8080",
        "http://[::1]:8080",
        "http://10.0.0.5",
        "http://172.16.3.4",
        "http://192.168.1.1",
        "http://100.64.0.1",
    ],
)
def test_private_and_loopback_targets_require_opt_in(raw):
    with pytest.raises(UnsafeOutboundURLError):
        validate_outbound_url(raw)
    validate_outbound_url(raw, OutboundURLPolicy(allow_private=True))


@pytest.mark.parametrize("raw", ["http://203.0.113.10:8080", "https://[2001:db8::1]:443/v1"])
def test_public_and_documentation_ip_literals_are_allowed(raw):
    validate_outbound_url(raw)


def test_hostname_requires_all_dns_answers_to_pass_policy():
    validate_outbound_url(
        "https://provider.example",
        resolver=lambda _host: ["203.0.113.4", "198.51.100.5"],
    )
    with pytest.raises(UnsafeOutboundURLError, match="10.0.0.2"):
        validate_outbound_url(
            "https://provider.example",
            resolver=lambda _host: ["203.0.113.4", "10.0.0.2"],
        )


def test_unresolvable_hostname_fails_closed():
    def failed_lookup(_host):
        raise OSError("no such host")

    with pytest.raises(UnsafeOutboundURLError, match="cannot resolve"):
        validate_outbound_url("https://missing.example", resolver=failed_lookup)


def test_whitelist_only_rejects_before_dns_lookup(monkeypatch):
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "true")
    monkeypatch.setattr(security, "_configured_whitelist", None)
    security.set_ssrf_whitelist_from_raw("allowed.example")
    called = False

    def lookup(_host):
        nonlocal called
        called = True
        return ["203.0.113.10"]

    with pytest.raises(UnsafeOutboundURLError, match="not in the SSRF whitelist"):
        validate_outbound_url("https://blocked.example", resolver=lookup)
    assert not called


def test_whitelisted_public_host_is_accepted_in_whitelist_only_mode(monkeypatch):
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "true")
    monkeypatch.setattr(security, "_configured_whitelist", None)
    security.set_ssrf_whitelist_from_raw("allowed.example")
    validate_outbound_url(
        "https://allowed.example",
        resolver=lambda _host: ["203.0.113.10"],
    )
