"""Policy-neutral IP classification shared by outbound security checks.

Ported from ``internal/ipclass/ipclass.go`` (see the repository LICENSE).
Callers choose which classes their policy permits; this module only classifies.
"""

from __future__ import annotations

from enum import IntEnum
import ipaddress


class IPClass(IntEnum):
    PUBLIC = 0
    INVALID = 1
    UNSPECIFIED = 2
    LOOPBACK = 3
    PRIVATE = 4
    CGNAT = 5
    LINK_LOCAL = 6
    MULTICAST = 7
    SITE_LOCAL_IPV6 = 8
    RESERVED = 9
    DOCUMENTATION = 10
    TRANSLATED = 11


_IPV4_RANGES: tuple[tuple[ipaddress.IPv4Network, IPClass], ...] = tuple(
    (ipaddress.ip_network(network), classification)
    for network, classification in (
        ("100.64.0.0/10", IPClass.CGNAT),
        ("0.0.0.0/8", IPClass.RESERVED),
        ("240.0.0.0/4", IPClass.RESERVED),
        ("198.18.0.0/15", IPClass.RESERVED),
        ("192.0.0.0/24", IPClass.RESERVED),
        ("192.0.2.0/24", IPClass.DOCUMENTATION),
        ("198.51.100.0/24", IPClass.DOCUMENTATION),
        ("203.0.113.0/24", IPClass.DOCUMENTATION),
    )
)
_IPV4_PRIVATE = tuple(
    ipaddress.ip_network(network)
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)
_IPV4_LOOPBACK = ipaddress.ip_network("127.0.0.0/8")
_IPV4_LINK_LOCAL = ipaddress.ip_network("169.254.0.0/16")
_IPV4_LINK_LOCAL_MULTICAST = ipaddress.ip_network("224.0.0.0/24")
_IPV6_PRIVATE = ipaddress.ip_network("fc00::/7")
_IPV6_LINK_LOCAL = ipaddress.ip_network("fe80::/10")


def classify(
    address: str | bytes | bytearray | ipaddress.IPv4Address | ipaddress.IPv6Address | None,
) -> tuple[IPClass, str]:
    """Return the Go-compatible policy class and reason for an IP address.

    Invalid and malformed values fail closed as ``INVALID``. IPv6 transition
    forms are inspected for restricted embedded IPv4 addresses.
    """
    try:
        if address is None:
            return IPClass.INVALID, "invalid address"
        if isinstance(address, (bytes, bytearray)) and len(address) not in (4, 16):
            return IPClass.INVALID, "invalid address"
        ip = ipaddress.ip_address(address)
        if isinstance(ip, ipaddress.IPv6Address) and ip.scope_id is not None:
            return IPClass.INVALID, "invalid address"
    except (ValueError, TypeError):
        return IPClass.INVALID, "invalid address"

    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _classify_ipv4(ip.ipv4_mapped)
    if isinstance(ip, ipaddress.IPv4Address):
        return _classify_ipv4(ip)
    return _classify_ipv6(ip)


def is_public(
    address: str | bytes | bytearray | ipaddress.IPv4Address | ipaddress.IPv6Address | None,
) -> bool:
    """Return whether the address is Public; malformed values are not public."""
    return classify(address)[0] == IPClass.PUBLIC


def _classify_ipv4(ip: ipaddress.IPv4Address) -> tuple[IPClass, str]:
    if any(ip in network for network in _IPV4_PRIVATE):
        return IPClass.PRIVATE, "private IP address"
    if ip in _IPV4_LOOPBACK:
        return IPClass.LOOPBACK, "loopback address"
    if ip in _IPV4_LINK_LOCAL:
        return IPClass.LINK_LOCAL, "link-local address"
    if ip in _IPV4_LINK_LOCAL_MULTICAST:
        return IPClass.LINK_LOCAL, "link-local address"
    if ip.is_multicast:
        return IPClass.MULTICAST, "multicast address"
    if ip.is_unspecified:
        return IPClass.UNSPECIFIED, "unspecified address"
    for network, classification in _IPV4_RANGES:
        if ip in network:
            return classification, f"restricted range {network}"
    return IPClass.PUBLIC, ""


def _classify_ipv6(ip: ipaddress.IPv6Address) -> tuple[IPClass, str]:
    packed = ip.packed
    if ip.is_unspecified:
        return IPClass.UNSPECIFIED, "unspecified address"
    if ip.is_loopback:
        return IPClass.LOOPBACK, "loopback address"
    if ip in _IPV6_LINK_LOCAL:
        return IPClass.LINK_LOCAL, "link-local address"
    if packed[:2] == b"\xff\x02":
        return IPClass.LINK_LOCAL, "link-local address"
    if ip.is_multicast:
        return IPClass.MULTICAST, "multicast address"
    if ip in _IPV6_PRIVATE:
        return IPClass.PRIVATE, "private IP address"

    if packed[:6] == bytes.fromhex("0064ff9b0001"):
        return IPClass.TRANSLATED, "local-use NAT64 translation address"
    if packed[0] == 0xFE and packed[1] & 0xC0 == 0xC0:
        return IPClass.SITE_LOCAL_IPV6, "site-local IPv6 address"
    if packed[:4] == bytes.fromhex("20010000"):
        return IPClass.TRANSLATED, "Teredo tunneling address"

    embedded, encoding = _embedded_ipv4(packed)
    if embedded is not None:
        classification, reason = _classify_ipv4(embedded)
        if classification != IPClass.PUBLIC:
            return IPClass.TRANSLATED, f"{encoding} {reason}"
    return IPClass.PUBLIC, ""


def _embedded_ipv4(packed: bytes) -> tuple[ipaddress.IPv4Address | None, str]:
    if packed[:2] == b"\x20\x02":
        return ipaddress.IPv4Address(packed[2:6]), "6to4 embedded"
    if packed[:4] == bytes.fromhex("0064ff9b") and packed[4:12] == bytes(8):
        return ipaddress.IPv4Address(packed[12:16]), "NAT64 embedded"
    if packed[:8] == bytes(8) and packed[8:10] == b"\xff\xff" and packed[10:12] == bytes(2):
        return ipaddress.IPv4Address(packed[12:16]), "IPv4-translated embedded"
    if packed[:12] == bytes(12):
        return ipaddress.IPv4Address(packed[12:16]), "IPv4-compatible"
    return None, ""
