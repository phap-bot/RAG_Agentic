"""Document-reader construction from the Go application's environment contract."""

from __future__ import annotations

import os
from typing import Optional

from .domain_reader import DocumentReader
from .domain_reader import GRPCDocumentReader
from .http_reader import HTTPDocumentReader


def create_document_reader(
    addr: Optional[str] = None,
    transport: Optional[str] = None,
) -> DocumentReader:
    """Build the configured reader without contacting the remote service.

    This mirrors ``internal/container.initDocReaderClient``.  An empty address
    intentionally creates a disconnected reader so callers can start before
    the service address is configured and reconnect later.
    """

    resolved_addr = os.getenv("DOCREADER_ADDR", "") if addr is None else addr
    resolved_addr = resolved_addr.strip()
    resolved_transport = (
        os.getenv("DOCREADER_TRANSPORT", "")
        if transport is None
        else transport
    ).strip().lower()
    if not resolved_transport:
        resolved_transport = "grpc"

    if resolved_transport in {"http", "https"}:
        # Preserve the Go initializer's compatibility behavior: bare HTTP
        # addresses receive an http:// prefix even when transport is "https".
        if resolved_addr and not resolved_addr.startswith(("http://", "https://")):
            resolved_addr = f"http://{resolved_addr}"
        return HTTPDocumentReader(resolved_addr)

    return GRPCDocumentReader(resolved_addr)
