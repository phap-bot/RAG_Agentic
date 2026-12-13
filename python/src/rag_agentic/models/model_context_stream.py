"""Ordered stream decoding for request-local model-context handles.

Stage order mirrors ``internal/modelcontext/stream.go``: resources, source
citations/handles, Wiki issues, MCP routing, then unresolved-resource filtering.
"""

from __future__ import annotations

from rag_agentic.models.model_context import (
    HandleStreamDecoder,
    HandleTable,
    SourceRegistry,
    SourceTextStreamDecoder,
)
from rag_agentic.models.resource_context import (
    OrphanResourceStreamFilter,
    ResourceRegistry,
    ResourceStreamDecoder,
)


class ModelContextStreamDecoder:
    """Compose request-local text decoders in the only safe processing order."""

    def __init__(
        self,
        *,
        sources: SourceRegistry,
        resources: ResourceRegistry | None = None,
        issues: HandleTable | None = None,
        mcp_servers: HandleTable | None = None,
        mcp_tools: HandleTable | None = None,
    ) -> None:
        self._resources = ResourceStreamDecoder(resources or ResourceRegistry())
        self._sources = SourceTextStreamDecoder(sources)
        self._issues = HandleStreamDecoder(issues or HandleTable("i", width=0, start=1))
        self._mcp_servers = HandleStreamDecoder(
            mcp_servers or HandleTable("ms", width=0, start=1)
        )
        self._mcp_tools = HandleStreamDecoder(
            mcp_tools or HandleTable("mt", width=0, start=1)
        )
        self._orphans = OrphanResourceStreamFilter()

    def feed(self, chunk: str) -> str:
        chunk = self._resources.feed(chunk)
        chunk = self._sources.feed(chunk)
        chunk = self._issues.feed(chunk)
        chunk = self._mcp_servers.feed(chunk)
        chunk = self._mcp_tools.feed(chunk)
        return self._orphans.feed(chunk)

    def flush(self) -> str:
        tail = self._resources.flush()
        tail = self._sources.feed(tail) + self._sources.flush()
        tail = self._issues.feed(tail) + self._issues.flush()
        tail = self._mcp_servers.feed(tail) + self._mcp_servers.flush()
        tail = self._mcp_tools.feed(tail) + self._mcp_tools.flush()
        return self._orphans.feed(tail) + self._orphans.flush()
