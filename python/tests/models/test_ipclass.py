import pytest

from rag_agentic.models.ipclass import IPClass, classify, is_public


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("8.8.8.8", IPClass.PUBLIC),
        ("2001:4860:4860::8888", IPClass.PUBLIC),
        ("127.0.0.1", IPClass.LOOPBACK),
        ("::1", IPClass.LOOPBACK),
        ("10.0.0.5", IPClass.PRIVATE),
        ("172.16.3.4", IPClass.PRIVATE),
        ("192.168.1.1", IPClass.PRIVATE),
        ("172.17.0.1", IPClass.PRIVATE),
        ("fd12:3456:789a::1", IPClass.PRIVATE),
        ("100.64.0.1", IPClass.CGNAT),
        ("169.254.169.254", IPClass.LINK_LOCAL),
        ("fe80::1", IPClass.LINK_LOCAL),
        ("0.0.0.0", IPClass.UNSPECIFIED),
        ("::", IPClass.UNSPECIFIED),
        ("239.1.2.3", IPClass.MULTICAST),
        ("224.0.0.1", IPClass.LINK_LOCAL),
        ("ff01::1", IPClass.MULTICAST),
        ("ff02::1", IPClass.LINK_LOCAL),
        ("255.255.255.255", IPClass.RESERVED),
        ("240.0.0.1", IPClass.RESERVED),
        ("198.18.0.1", IPClass.RESERVED),
        ("192.0.0.1", IPClass.RESERVED),
        ("192.0.2.1", IPClass.DOCUMENTATION),
        ("198.51.100.1", IPClass.DOCUMENTATION),
        ("203.0.113.10", IPClass.DOCUMENTATION),
        ("2001:db8::1", IPClass.PUBLIC),
        ("::ffff:169.254.169.254", IPClass.LINK_LOCAL),
        ("2002:a9fe:a9fe::1", IPClass.TRANSLATED),
        ("64:ff9b:1::a9fe:a9fe", IPClass.TRANSLATED),
        ("64:ff9b::a9fe:a9fe", IPClass.TRANSLATED),
        ("::169.254.169.254", IPClass.TRANSLATED),
        ("::ffff:0:169.254.169.254", IPClass.TRANSLATED),
        ("::ffff:0:10.0.0.1", IPClass.TRANSLATED),
        ("2002:c0a8:0101::1", IPClass.TRANSLATED),
        ("2001:0000:4136:e378:8000:63bf:3fff:fdd2", IPClass.TRANSLATED),
        ("2002:0808:0808::1", IPClass.PUBLIC),
        ("::ffff:0:8.8.8.8", IPClass.PUBLIC),
        ("64:ff9b::0808:0808", IPClass.PUBLIC),
        ("fec0::1", IPClass.SITE_LOCAL_IPV6),
    ],
)
def test_classify_matches_outbound_ip_policy(raw, expected):
    actual, reason = classify(raw)

    assert actual == expected
    assert (reason == "") == (expected == IPClass.PUBLIC)


@pytest.mark.parametrize("raw", [None, b"", b"\x0a\x00\x00"])
def test_malformed_addresses_fail_closed(raw):
    actual, reason = classify(raw)

    assert actual == IPClass.INVALID
    assert reason == "invalid address"
    assert not is_public(raw)


def test_translated_addresses_report_the_wrapping_encoding():
    assert classify("2002:a9fe:a9fe::1")[1].startswith("6to4 embedded")
    assert classify("64:ff9b::a9fe:a9fe")[1].startswith("NAT64 embedded")
    assert classify("2001:0000:4136:e378:8000:63bf:3fff:fdd2")[1] == "Teredo tunneling address"
