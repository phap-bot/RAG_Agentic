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


__all__ = ["OutboundURLPolicy", "UnsafeOutboundURLError", "validate_outbound_url"]
