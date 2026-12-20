"""Shared SSRF-safe transport for remote rerank clients.

Ports ``internal/models/rerank/transport.go``: each resolved reranker gets an
independent request timeout while clients share an idle connection pool.
"""

from __future__ import annotations

import ssl

from rag_agentic.models.http_transport import HTTPClientConfig, HTTPConnectionPool, SSRFHTTPClient


DEFAULT_RERANK_REQUEST_TIMEOUT_SECONDS = 60
_SHARED_RERANK_CONNECTION_POOL = HTTPConnectionPool()
_SHARED_RERANK_SSL_CONTEXT = ssl.create_default_context()


def new_rerank_http_client(timeout_seconds: int) -> SSRFHTTPClient:
    """Create a rerank client with its resolved timeout and the shared pool."""
    if timeout_seconds <= 0:
        timeout_seconds = DEFAULT_RERANK_REQUEST_TIMEOUT_SECONDS
    return SSRFHTTPClient(
        HTTPClientConfig(timeout=float(timeout_seconds)),
        ssl_context=_SHARED_RERANK_SSL_CONTEXT,
        connection_pool=_SHARED_RERANK_CONNECTION_POOL,
    )
