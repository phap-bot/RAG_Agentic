"""Shared SSRF-safe HTTP connections for remote embedding clients."""

from __future__ import annotations

import ssl

from rag_agentic.models.http_transport import HTTPClientConfig, HTTPConnectionPool, SSRFHTTPClient


_SHARED_EMBEDDING_CONNECTION_POOL = HTTPConnectionPool()
_SHARED_EMBEDDING_SSL_CONTEXT = ssl.create_default_context()


def new_embedding_http_client(timeout: float | None) -> SSRFHTTPClient:
    """Create a client with its own timeout and the shared idle connection pool."""
    return SSRFHTTPClient(
        HTTPClientConfig(timeout=timeout),
        ssl_context=_SHARED_EMBEDDING_SSL_CONTEXT,
        connection_pool=_SHARED_EMBEDDING_CONNECTION_POOL,
    )
