"""Outbound URL policy ported from ``internal/utils/security.go``.

Validation checks the URL and its DNS answers. The HTTP transport must repeat
IP validation while dialing and after redirects to prevent rebinding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
import re
import socket
from urllib.parse import urlsplit
from urllib.request import getproxies

from rag_agentic.models.ipclass import IPClass, classify


_RESTRICTED_HOSTNAMES = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "metadata.google.internal",
    "metadata.tencentyun.com",
    "metadata.aws.internal",
    "host.docker.internal",
    "gateway.docker.internal",
    "kubernetes.docker.internal",
    "kubernetes",
    "kubernetes.default",
    "kubernetes.default.svc",
    "kubernetes.default.svc.cluster.local",
}
_RESTRICTED_HOST_SUFFIXES = (
    ".local",
    ".localhost",
    ".internal",
    ".corp",
    ".lan",
    ".home",
    ".localdomain",
    ".svc.cluster.local",
    ".pod.cluster.local",
)
_RESTRICTED_PORTS = {
    "22", "23", "25", "445", "3389", "5432", "3306", "6379",
    "27017", "9200", "2379", "2380", "8500", "4001",
}
_IP_LIKE_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE if index in (3, 4, 5, 6, 7, 8) else 0)
    for index, pattern in enumerate(
        (
            r"^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$",
            r"^\d{8,10}$",
            r"^0[0-7]+\.",
            r"^0x[0-9a-f]+\.",
            r"^0x[0-9a-f]{6,8}$",
            r"^[0-9a-f:]+::[0-9a-f:]*$",
            r"^[0-9a-f]{1,4}(:[0-9a-f]{1,4}){7}$",
            r"^::ffff:\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$",
            r"^\[[0-9a-f:]+\]$",
        )
    )
)


@dataclass
class _Whitelist:
    exact_hosts: set[str] = field(default_factory=set)
    suffix_hosts: list[str] = field(default_factory=list)
    cidr_networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = field(default_factory=list)


_configured_whitelist: _Whitelist | None = None


def set_ssrf_whitelist_from_raw(raw: str) -> None:
    """Replace the runtime whitelist, as system settings do in Go."""
    global _configured_whitelist
    _configured_whitelist = _parse_whitelist(raw)


def _parse_whitelist(raw: str) -> _Whitelist:
    result = _Whitelist()
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "/" in entry:
            try:
                result.cidr_networks.append(ipaddress.ip_network(entry, strict=False))
            except ValueError:
                continue
            continue
        if entry.startswith("*."):
            if len(entry) > 2:
                result.suffix_hosts.append(entry[1:].lower())
            continue
        if "*" in entry:
            continue
        result.exact_hosts.add(entry.lower())
    return result


def _load_whitelist() -> _Whitelist:
    if _configured_whitelist is not None:
        return _configured_whitelist
    raw = ",".join(
        value.strip()
        for value in (os.getenv("SSRF_WHITELIST", ""), os.getenv("SSRF_WHITELIST_EXTRA", ""))
        if value.strip()
    )
    return _parse_whitelist(raw)


def is_whitelisted(hostname: str) -> bool:
    """Match whitelist names and IP literals; optionally check CIDR DNS answers."""
    whitelist = _load_whitelist()
    if _whitelisted_by_name(whitelist, hostname):
        return True
    if not whitelist.cidr_networks or _parse_ip(hostname) is not None or ssrf_whitelist_only_enabled():
        return False
    try:
        addresses = _lookup_ips(hostname)
    except OSError:
        return False
    return any(
        address.version == network.version and address in network
        for address in addresses
        for network in whitelist.cidr_networks
    )


def ssrf_whitelist_only_enabled() -> bool:
    raw = os.getenv("SSRF_DNS_WHITELIST_ONLY", "").strip()
    if not raw:
        return False
    lowered = raw.lower()
    if lowered in ("1", "t", "true"):
        return True
    if lowered in ("0", "f", "false"):
        return False
    return True


def validate_url_for_ssrf(raw_url: str) -> None:
    """Raise ``ValueError`` when an outbound HTTP(S) URL violates policy."""
    if raw_url == "":
        return
    normalized = raw_url if "://" in raw_url else "https://" + raw_url
    try:
        parsed = urlsplit(normalized)
        hostname = parsed.hostname or ""
        scheme = parsed.scheme.lower()
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid URL: {exc}") from exc
    if not hostname:
        raise ValueError("URL has no hostname")
    if scheme not in ("http", "https"):
        raise ValueError(f"invalid scheme: {scheme} (only http/https allowed)")

    whitelist = _load_whitelist()
    if _whitelisted_by_name(whitelist, hostname):
        return
    if ssrf_whitelist_only_enabled():
        raise ValueError(
            f"host is not in the SSRF whitelist: {hostname} "
            "(SSRF_DNS_WHITELIST_ONLY is on; add it to SSRF_WHITELIST to allow it)"
        )
    if whitelist.cidr_networks and _parse_ip(hostname) is None:
        try:
            addresses = _lookup_ips(hostname)
        except OSError:
            addresses = []
        if any(
            address.version == network.version and address in network
            for address in addresses
            for network in whitelist.cidr_networks
        ):
            return

    safe, reason = is_ssrf_safe_url(normalized)
    if not safe:
        raise ValueError(f"SSRF validation failed: {reason}")


def is_ssrf_safe_url(raw_url: str) -> tuple[bool, str]:
    """Return the Go validator's verdict and diagnostic for a non-whitelisted URL."""
    if not raw_url:
        return False, "URL is empty"
    if len(raw_url) > 2048:
        return False, "URL exceeds maximum length"
    try:
        parsed = urlsplit(raw_url)
        scheme = parsed.scheme.lower()
        hostname = parsed.hostname or ""
        port = parsed.port
    except ValueError as exc:
        return False, f"invalid URL format: {exc}"
    if scheme not in ("http", "https"):
        return False, f"invalid scheme: {scheme} (only http/https allowed)"
    if not hostname:
        return False, "URL has no hostname"
    lower_host = hostname.lower()
    if lower_host in _RESTRICTED_HOSTNAMES:
        return False, f"hostname {hostname} is restricted"
    for suffix in _RESTRICTED_HOST_SUFFIXES:
        if lower_host.endswith(suffix):
            return False, f"hostname suffix {suffix} is restricted"
    if _parse_ip(hostname) is not None:
        return False, "direct IP address access is not allowed, use domain name or add to SSRF_WHITELIST"
    if any(pattern.search(hostname) for pattern in _IP_LIKE_PATTERNS):
        return False, "IP-like hostname format is not allowed"
    port_text = str(port) if port is not None else ""
    if port_text in _RESTRICTED_PORTS:
        return False, f"port {port_text} is blocked for security reasons"

    try:
        addresses = _lookup_ips(hostname)
    except OSError:
        return False, f"DNS resolution failed for hostname {hostname}: cannot verify if it resolves to safe IP"
    if not addresses:
        return False, f"DNS resolution failed for hostname {hostname}: cannot verify if it resolves to safe IP"
    for address in addresses:
        classification, reason = classify(address)
        if classification != IPClass.PUBLIC:
            return False, f"hostname {hostname} resolves to restricted IP {address}: {reason}"
    return True, ""


def _whitelisted_by_name(whitelist: _Whitelist, hostname: str) -> bool:
    lower = hostname.lower()
    if lower in whitelist.exact_hosts:
        return True
    if any(lower.endswith(suffix) or lower == suffix[1:] for suffix in whitelist.suffix_hosts):
        return True
    address = _parse_ip(hostname)
    return address is not None and any(
        address.version == network.version and address in network for network in whitelist.cidr_networks
    )


def _parse_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _lookup_ips(hostname: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    records = _lookup_records(hostname, None, type=socket.SOCK_STREAM)
    return [ipaddress.ip_address(record[4][0]) for record in records]


def _lookup_records(hostname: str, port: int | None, *, type: int):
    return socket.getaddrinfo(hostname, port, type=type)


def dial_safe_socket(
    host: str,
    port: int,
    *,
    timeout: float = 5.0,
    resolver=None,
    dialer=None,
):
    """Connect to validated DNS answers without resolving the hostname twice.

    The returned socket is connected to a validated IP. HTTPS callers must
    still use the original hostname for TLS SNI and certificate validation.
    """
    resolver = resolver or _lookup_records
    dialer = dialer or socket.create_connection
    address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"

    if _is_system_proxy(address) or is_whitelisted(host):
        return dialer((host, port), timeout=timeout)

    if ssrf_whitelist_only_enabled() and _parse_ip(host) is None:
        if not _whitelisted_by_name(_load_whitelist(), host):
            raise ValueError(
                f"connection blocked: host is not in the SSRF whitelist: {host} "
                "(SSRF_DNS_WHITELIST_ONLY is on; add it to SSRF_WHITELIST to allow it)"
            )

    port_text = str(port)
    if port_text in _RESTRICTED_PORTS:
        raise ValueError(f"connection blocked: port {port} is restricted")
    lower_host = host.lower()
    if lower_host in _RESTRICTED_HOSTNAMES:
        raise ValueError(f"connection blocked: hostname {host} is restricted")
    for suffix in _RESTRICTED_HOST_SUFFIXES:
        if lower_host.endswith(suffix):
            raise ValueError(f"connection blocked: hostname suffix {suffix} is restricted")

    try:
        records = resolver(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise OSError(f"DNS resolution failed for {host}: {exc}") from exc
    if not records:
        raise OSError(f"DNS resolution returned no addresses for {host}")

    pinned_addresses: list[str] = []
    for record in records:
        try:
            ip = ipaddress.ip_address(record[4][0])
        except (IndexError, TypeError, ValueError) as exc:
            raise OSError(f"DNS resolution returned an invalid address for {host}") from exc
        classification, reason = classify(ip)
        if classification != IPClass.PUBLIC:
            raise ValueError(f"connection blocked: {host} resolves to restricted IP {ip} ({reason})")
        pinned_addresses.append(str(ip))

    last_error: OSError | None = None
    for ip in pinned_addresses:
        try:
            return dialer((ip, port), timeout=timeout)
        except OSError as exc:
            last_error = exc
    raise OSError(f"failed to connect to validated addresses for {host}: {last_error}") from last_error


def _is_system_proxy(address: str) -> bool:
    for proxy in getproxies().values():
        try:
            parsed = urlsplit(proxy if "://" in proxy else "http://" + proxy)
        except ValueError:
            continue
        if parsed.netloc.lower() == address.lower():
            return True
    return False
