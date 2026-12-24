"""HTTP client configured with the sandbox endpoint and dial-time policy."""

from __future__ import annotations

from rag_agentic.models.http_transport import HTTPClientConfig, SSRFHTTPClient
from rag_agentic.sandbox.outbound_url_policy import (
    OutboundURLPolicy,
    guarded_dial_socket,
    validate_outbound_url,
)


def new_sandbox_http_client(
    policy: OutboundURLPolicy = OutboundURLPolicy(),
    *,
    timeout: float | None = 30.0,
    max_redirects: int = 10,
) -> SSRFHTTPClient:
    """Create an HTTP client applying one sandbox policy to URLs and sockets.

    URL validation runs on every redirect. The dial callback independently
    validates and pins each concrete connection address, closing DNS rebinding.
    No connection pool is shared across policies.
    """

    def validate(url: str) -> None:
        validate_outbound_url(url, policy)

    def dial(host: str, port: int, dial_timeout: float | None):
        address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        return guarded_dial_socket(
            "tcp",
            address,
            policy,
            timeout=10.0 if dial_timeout is None else dial_timeout,
        )

    return SSRFHTTPClient(
        HTTPClientConfig(
            timeout=timeout,
            max_redirects=max_redirects,
            url_validator=validate,
            dial_socket=dial,
        )
    )


__all__ = ["new_sandbox_http_client"]
