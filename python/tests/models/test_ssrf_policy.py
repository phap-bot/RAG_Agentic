import ipaddress
import re
import socket

import pytest

from rag_agentic.models import security


@pytest.fixture(autouse=True)
def isolate_ssrf_configuration(monkeypatch):
    previous = security._configured_whitelist
    security._configured_whitelist = None
    monkeypatch.delenv("SSRF_WHITELIST", raising=False)
    monkeypatch.delenv("SSRF_WHITELIST_EXTRA", raising=False)
    monkeypatch.delenv("SSRF_DNS_WHITELIST_ONLY", raising=False)
    yield
    security._configured_whitelist = previous


def test_whitelisted_literal_and_wildcard_skip_dns(monkeypatch):
    monkeypatch.setattr(security, "_lookup_ips", lambda host: pytest.fail(f"unexpected DNS lookup: {host}"))
    security.set_ssrf_whitelist_from_raw("203.0.113.5,*.example.com")

    assert security.validate_url_for_ssrf("https://203.0.113.5/v1") is None
    assert security.validate_url_for_ssrf("https://api.example.com/v1") is None
    assert security.validate_url_for_ssrf("https://example.com/v1") is None


def test_whitelist_does_not_allow_non_http_scheme():
    security.set_ssrf_whitelist_from_raw("example.com")

    with pytest.raises(ValueError, match="only http/https allowed"):
        security.validate_url_for_ssrf("gopher://example.com/_stats")


def test_whitelist_only_refuses_host_before_dns(monkeypatch):
    security.set_ssrf_whitelist_from_raw("api.internal")
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "true")
    monkeypatch.setattr(security, "_lookup_ips", lambda host: pytest.fail(f"unexpected DNS lookup: {host}"))

    with pytest.raises(ValueError, match="host is not in the SSRF whitelist"):
        security.validate_url_for_ssrf("https://outside.invalid/v1")
    assert security.validate_url_for_ssrf("https://api.internal/v1") is None


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("gopher://example.com/_stats", "only http/https allowed"),
        ("https://localhost/v1", "hostname localhost is restricted"),
        ("https://service.internal/v1", "hostname suffix .internal is restricted"),
        ("https://2130706433/", "IP-like hostname format is not allowed"),
        ("https://example.com:6379/", "port 6379 is blocked for security reasons"),
    ],
)
def test_unsafe_urls_are_rejected_without_dns(url, reason, monkeypatch):
    monkeypatch.setattr(security, "_lookup_ips", lambda host: pytest.fail(f"unexpected DNS lookup: {host}"))
    security.set_ssrf_whitelist_from_raw("")

    with pytest.raises(ValueError, match=re.escape(reason)):
        security.validate_url_for_ssrf(url)


def test_dns_answers_are_classified_using_ipclass(monkeypatch):
    monkeypatch.setattr(
        security,
        "_lookup_ips",
        lambda host: [ipaddress.ip_address("169.254.169.254")],
    )
    security.set_ssrf_whitelist_from_raw("")

    with pytest.raises(ValueError, match="resolves to restricted IP 169.254.169.254"):
        security.validate_url_for_ssrf("https://metadata.example/v1")


def test_cidr_whitelist_matches_ip_literal_without_dns():
    security.set_ssrf_whitelist_from_raw("2001:db8::/32")

    assert security.validate_url_for_ssrf("https://[2001:db8::1]/v1") is None


def test_cidr_whitelist_can_match_dns_answer(monkeypatch):
    security.set_ssrf_whitelist_from_raw("203.0.113.0/24")
    monkeypatch.setattr(security, "_lookup_ips", lambda host: [ipaddress.ip_address("203.0.113.8")])

    assert security.validate_url_for_ssrf("https://gateway.example/v1") is None


def test_whitelist_query_uses_cidr_dns_fallback_only_when_allowed(monkeypatch):
    security.set_ssrf_whitelist_from_raw("203.0.113.0/24")
    monkeypatch.setattr(security, "_lookup_ips", lambda host: [ipaddress.ip_address("203.0.113.8")])

    assert security.is_whitelisted("gateway.example")
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", "true")
    assert not security.is_whitelisted("gateway.example")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("", False), ("false", False), ("0", False), ("t", True), ("yes", True), ("on", True)],
)
def test_whitelist_only_switch_matches_go_bool_and_fails_closed(raw, expected, monkeypatch):
    monkeypatch.setenv("SSRF_DNS_WHITELIST_ONLY", raw)

    assert security.ssrf_whitelist_only_enabled() is expected


@pytest.mark.parametrize(
    ("url", "reason"),
    [
        ("https://8.8.8.8/v1", "direct IP address access is not allowed"),
        ("https://[2001:4860:4860::8888]/v1", "direct IP address access is not allowed"),
        ("https://0177.0.0.1/", "IP-like hostname format is not allowed"),
        ("https://0x7f.0.0.1/", "IP-like hostname format is not allowed"),
        ("https://metadata.tencentyun.com/latest/", "hostname metadata.tencentyun.com is restricted"),
        ("https://host.example:3306/", "port 3306 is blocked for security reasons"),
        ("https://" + "a" * 2050 + ".com/", "URL exceeds maximum length"),
    ],
)
def test_full_ssrf_rules_block_known_obfuscations_and_internal_targets(url, reason, monkeypatch):
    security.set_ssrf_whitelist_from_raw("")
    monkeypatch.setattr(security, "_lookup_ips", lambda host: pytest.fail(f"unexpected DNS lookup: {host}"))

    with pytest.raises(ValueError, match=re.escape(reason)):
        security.validate_url_for_ssrf(url)


def test_dns_failure_fails_closed(monkeypatch):
    security.set_ssrf_whitelist_from_raw("")
    monkeypatch.setattr(security, "_lookup_ips", lambda host: (_ for _ in ()).throw(socket.gaierror("offline")))

    with pytest.raises(ValueError, match="DNS resolution failed"):
        security.validate_url_for_ssrf("https://gateway.example/v1")
