"""Outbound URL policy for tenant-configured sandbox control planes.

This is intentionally distinct from model-provider SSRF validation: sandbox
providers may use public IP literals, and self-hosted deployments may opt in
to private endpoints. Link-local and non-routable address classes stay blocked.
"""

from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import socket
from typing import Callable
from urllib.parse import urlsplit

from rag_agentic.models.ipclass import IPClass, classify
from rag_agentic.models.security import is_whitelisted, ssrf_whitelist_only_enabled


class UnsafeOutboundURLError(ValueError):
    """A sandbox endpoint URL is unsafe under its configured policy."""


@dataclass(frozen=True, slots=True)
class OutboundURLPolicy:
    allow_private: bool = False


IPResolver = Callable[[str], list[str | ipaddress.IPv4Address | ipaddress.IPv6Address]]
Dialer = Callable[[str, int, float], socket.socket]


def validate_outbound_url(
    raw: str,
    policy: OutboundURLPolicy = OutboundURLPolicy(),
    *,
    resolver: IPResolver | None = None,
) -> None:
    """Validate HTTP(S), whitelist-only restrictions, and every DNS answer."""
    raw = raw.strip()
    if not raw:
        raise UnsafeOutboundURLError("sandbox: unsafe outbound URL: empty URL")
    try:
        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        host = parsed.hostname or ""
        # Accessing port forces urllib to reject malformed port syntax, as the
        # Go URL parser does before policy checks.
        _ = parsed.port
    except ValueError as exc:
        raise UnsafeOutboundURLError(f"sandbox: unsafe outbound URL: {exc}") from exc
    if scheme not in ("http", "https"):
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: scheme {parsed.scheme!r} is not allowed"
        )
    if not host:
        raise UnsafeOutboundURLError("sandbox: unsafe outbound URL: missing host")

    if ssrf_whitelist_only_enabled() and not is_whitelisted(host):
        raise UnsafeOutboundURLError(
            "sandbox: unsafe outbound URL: host is not in the SSRF whitelist: "
            f"{host} (SSRF_DNS_WHITELIST_ONLY is on; add it to SSRF_WHITELIST to allow it)"
        )

    lower_host = host.lower()
    if lower_host.endswith(".local"):
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: host {host!r} is mDNS-local"
        )
    if lower_host == "localhost" or lower_host.endswith(".localhost"):
        if not policy.allow_private:
            raise UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: host {host!r} is loopback; "
                "enable private endpoints for this workspace config"
            )
        return

    address = _parse_ip(host)
    if address is not None:
        _check_ip(address, policy)
        return

    lookup = resolver or _lookup_ips
    try:
        addresses = lookup(host)
    except (OSError, socket.gaierror) as exc:
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: cannot resolve {host!r}: {exc}"
        ) from exc
    for raw_address in addresses:
        address = _parse_ip(raw_address)
        if address is None:
            raise UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: host {host!r} resolved to an invalid address"
            )
        try:
            _check_ip(address, policy)
        except UnsafeOutboundURLError as exc:
            raise UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: host {host!r} resolves to {address}"
            ) from exc


def dial_control_address(address: str, policy: OutboundURLPolicy = OutboundURLPolicy()) -> None:
    """Validate the concrete ``host:port`` supplied to Go's DialControl hook."""
    host, _port = _split_host_port(address)
    ip = _parse_ip(host)
    if ip is None:
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: dial address {host!r} is not an IP"
        )
    _check_ip(ip, policy)


def guarded_dial_socket(
    network: str,
    address: str,
    policy: OutboundURLPolicy = OutboundURLPolicy(),
    *,
    timeout: float = 10.0,
    resolver: Callable[[str, int], list[str | ipaddress.IPv4Address | ipaddress.IPv6Address]] | None = None,
    dialer: Dialer | None = None,
) -> socket.socket:
    """Whitelist-check, resolve, validate and connect to a pinned IP address.

    Every concrete answer is judged at the connection boundary. Unsafe answers
    are skipped as Go's Dialer can continue to its next address; if no safe
    connection succeeds, the final policy or socket error is raised.
    """
    host, port = _split_host_port(address)
    if ssrf_whitelist_only_enabled() and not is_whitelisted(host):
        raise UnsafeOutboundURLError(
            "sandbox: unsafe outbound URL: host is not in the SSRF whitelist: "
            f"{host} (SSRF_DNS_WHITELIST_ONLY is on; add it to SSRF_WHITELIST to allow it)"
        )

    literal = _parse_ip(host)
    if literal is not None:
        candidates = [literal]
    else:
        lookup = resolver or _resolve_dial_addresses
        candidates = lookup(host, port)
    if not candidates:
        raise OSError(f"sandbox: unsafe outbound URL: DNS resolution returned no addresses for {host!r}")

    connect = dialer or _connect_tcp
    last_error: Exception | None = None
    for candidate in candidates:
        ip = _parse_ip(candidate)
        if ip is None:
            last_error = UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: resolved dial address for {host!r} is not an IP"
            )
            continue
        if (network.endswith("4") and ip.version != 4) or (network.endswith("6") and ip.version != 6):
            continue
        try:
            _check_ip(ip, policy)
        except UnsafeOutboundURLError as exc:
            last_error = exc
            continue
        try:
            connection = connect(str(ip), port, timeout)
        except OSError as exc:
            last_error = exc
            continue
        connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        return connection
    if last_error is not None:
        raise last_error
    raise OSError(f"sandbox: unable to dial {network} address {address!r}")


def _check_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address, policy: OutboundURLPolicy) -> None:
    category, reason = classify(address)
    if category in (IPClass.PUBLIC, IPClass.DOCUMENTATION):
        return
    if category in (IPClass.LOOPBACK, IPClass.PRIVATE, IPClass.CGNAT):
        if policy.allow_private:
            return
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: address {address} is private; "
            "enable private endpoints for this workspace config"
        )
    raise UnsafeOutboundURLError(
        f"sandbox: unsafe outbound URL: address {address} is never routable "
        f"to a sandbox ({reason})"
    )


def _parse_ip(value: str | ipaddress.IPv4Address | ipaddress.IPv6Address):
    if isinstance(value, (ipaddress.IPv4Address, ipaddress.IPv6Address)):
        return value
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _lookup_ips(host: str) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    records = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return [ipaddress.ip_address(record[4][0]) for record in records]


def _resolve_dial_addresses(
    host: str, port: int
) -> list[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [ipaddress.ip_address(record[4][0]) for record in records]


def _connect_tcp(host: str, port: int, timeout: float) -> socket.socket:
    return socket.create_connection((host, port), timeout=timeout)


def _split_host_port(address: str) -> tuple[str, int]:
    if address.startswith("["):
        end = address.find("]")
        if end < 0 or address[end + 1 : end + 2] != ":":
            raise UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: cannot parse dial address {address!r}"
            )
        host, port_text = address[1:end], address[end + 2 :]
    else:
        host, separator, port_text = address.rpartition(":")
        if not separator or ":" in host:
            raise UnsafeOutboundURLError(
                f"sandbox: unsafe outbound URL: cannot parse dial address {address!r}"
            )
    if not host:
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: cannot parse dial address {address!r}"
        )
    try:
        port = int(port_text)
    except ValueError as exc:
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: cannot parse dial address {address!r}"
        ) from exc
    if not 0 <= port <= 65535:
        raise UnsafeOutboundURLError(
            f"sandbox: unsafe outbound URL: cannot parse dial address {address!r}"
        )
    return host, port


__all__ = [
    "OutboundURLPolicy",
    "UnsafeOutboundURLError",
    "dial_control_address",
    "guarded_dial_socket",
    "validate_outbound_url",
]
