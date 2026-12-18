"""MCP SDK adapter using the backend's SSRF-pinned outbound HTTP transport.

The application supplies an authorized connection provider that resolves stored
credentials only for the active tenant/principal. Secret-bearing connection
objects remain inside this adapter and are never included in catalog output.
"""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
import httpx
import json
import threading
from typing import Any, Protocol
from uuid import uuid4

from mcp import ClientSession
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import Implementation

from rag_agentic.agent.mcp_catalog import MCPDirectoryTool, MCPRequestScope, MCPService, MCPToolDefinition
from rag_agentic.agent.mcp_result import MCPCallResult, MCPContentItem, normalize_call_result
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.http_transport import (
    HTTPClientConfig,
    HTTPError,
    HTTPResponse,
    SSRFHTTPClient,
)
from rag_agentic.models.security import validate_url_for_ssrf
from rag_agentic.models.agent import ToolResult


MAX_MCP_REQUEST_BYTES = 16 << 20
MAX_MCP_CAPTURE_BYTES = 32 << 20
MAX_MCP_TOOL_LIST_PAGES = 100
MAX_MCP_TOOLS_PER_SERVICE = 2000
MAX_MCP_TOOL_SCHEMA_BYTES = 256 << 10
_DEFAULT_MCP_TIMEOUT_SECONDS = 30.0
_BASE_EXCEPTION_GROUP = getattr(builtins, "BaseExceptionGroup", ())


@dataclass(frozen=True)
class MCPConnectionConfig:
    """Secret-bearing connection settings resolved from authorized storage."""

    service_id: str
    name: str
    url: str
    transport_type: str = "http-streamable"
    enabled: bool = True
    description: str = ""
    usage_instructions: str = ""
    updated_at: datetime | None = None
    headers: Mapping[str, str] = field(default_factory=dict)
    auth_type: str = ""
    api_key: str = ""
    api_key_header: str = "X-API-Key"
    token: str = ""
    custom_headers: Mapping[str, str] = field(default_factory=dict)
    timeout_seconds: float = _DEFAULT_MCP_TIMEOUT_SECONDS

    def request_headers(self) -> dict[str, str]:
        headers = dict(self.headers)
        if self.auth_type == "api_key":
            if self.api_key:
                headers[self.api_key_header or "X-API-Key"] = self.api_key
        elif self.auth_type == "bearer":
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
        elif self.auth_type in ("", "none"):
            # Backward compatibility for services created before auth_type was
            # persisted; explicit strategies never send credentials twice.
            if self.api_key:
                headers["X-API-Key"] = self.api_key
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
        elif self.auth_type == "oauth":
            raise MCPAuthenticationRequired(
                "OAuth MCP transport is not configured for this Python runtime"
            )
        else:
            raise ValueError("unsupported MCP authentication strategy")
        headers.update(self.custom_headers)
        return headers

    def timeout(self) -> float:
        return self.timeout_seconds if self.timeout_seconds > 0 else _DEFAULT_MCP_TIMEOUT_SECONDS


class MCPConnectionProvider(Protocol):
    """Resolve a service under tenant/principal authorization on every call."""

    def get_connection(
        self, scope: MCPRequestScope, service_id: str,
    ) -> MCPConnectionConfig | None: ...


class MCPAuthenticationRequired(RuntimeError):
    """The remote service rejected this connection's credentials."""

    authentication_required = True


class SSRFAsyncHTTPTransport(httpx.AsyncBaseTransport):
    """HTTPX async bridge to ``SSRFHTTPClient`` without changing its socket policy."""

    def __init__(
        self,
        client: SSRFHTTPClient,
        cancellation_event: threading.Event | None = None,
        *,
        raw_numbers: Mapping[str, str] | None = None,
    ) -> None:
        self._client = client
        self._cancellation_event = cancellation_event
        self._raw_numbers = dict(raw_numbers or {})
        self._request_methods: dict[str, str] = {}
        self._responses: dict[str, Mapping[str, Any]] = {}

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        if len(body) > MAX_MCP_REQUEST_BYTES:
            raise ValueError("MCP request exceeds the supported body size")
        body = self._restore_raw_numbers(body)
        request_id = self._track_request(body)
        headers = {
            key: value for key, value in request.headers.multi_items()
            if key.casefold() not in ("transfer-encoding", "content-length")
        }
        if body:
            headers["Content-Length"] = str(len(body))
        try:
            response = await asyncio.to_thread(
                self._client.request,
                request.method,
                str(request.url),
                headers=headers,
                body=body,
                cancellation_event=self._cancellation_event,
            )
        except HTTPError as exc:
            if exc.status == 401:
                raise MCPAuthenticationRequired("MCP server rejected the configured credentials") from exc
            return httpx.Response(
                status_code=exc.status,
                headers=exc.headers,
                content=exc.body.encode("utf-8", errors="replace"),
                request=request,
            )

        stream = _HTTPXResponseStream(response, self, request_id)
        return httpx.Response(
            status_code=response.status,
            headers=response.headers,
            stream=stream,
            request=request,
        )

    async def aclose(self) -> None:
        return None

    def _restore_raw_numbers(self, body: bytes) -> bytes:
        for marker, number in self._raw_numbers.items():
            quoted_marker = json.dumps(marker, ensure_ascii=False).encode("utf-8")
            body = body.replace(quoted_marker, number.encode("ascii"))
        return body

    def _track_request(self, body: bytes) -> str:
        try:
            message = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return ""
        if not isinstance(message, Mapping) or message.get("method") != "tools/call":
            return ""
        request_id = message.get("id")
        if request_id is None:
            return ""
        key = str(request_id)
        self._request_methods[key] = "tools/call"
        return key

    def _capture(self, request_id: str, payload: bytes) -> None:
        if not request_id or len(payload) > MAX_MCP_CAPTURE_BYTES:
            return
        try:
            message = json.loads(payload, parse_float=Decimal, parse_int=int)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            return
        if not isinstance(message, Mapping) or str(message.get("id", "")) != request_id:
            return
        if isinstance(message.get("result"), Mapping):
            self._responses[request_id] = message["result"]

    def call_response(self) -> Mapping[str, Any] | None:
        for request_id in reversed(tuple(self._request_methods)):
            response = self._responses.get(request_id)
            if response is not None:
                return response
        return None


class _HTTPXResponseStream(httpx.AsyncByteStream):
    def __init__(self, response: HTTPResponse, owner: SSRFAsyncHTTPTransport, request_id: str) -> None:
        self._response = response
        self._owner = owner
        self._request_id = request_id
        self._captured = bytearray()
        self._sse_data: list[bytes] = []
        self._sse_line = bytearray()
        self._is_sse = "text/event-stream" in next(
            (value.casefold() for key, value in response.headers.items() if key.casefold() == "content-type"),
            "",
        )
        self._closed = False

    async def __aiter__(self):
        try:
            while True:
                chunk = await asyncio.to_thread(self._response.read, 64 * 1024)
                if not chunk:
                    self._finish_capture()
                    return
                if self._is_sse:
                    self._capture_sse_chunk(chunk)
                elif len(self._captured) + len(chunk) <= MAX_MCP_CAPTURE_BYTES:
                    self._captured.extend(chunk)
                yield chunk
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.to_thread(self._response.close)

    def _finish_capture(self) -> None:
        if self._is_sse:
            if self._sse_line:
                self._consume_sse_line(bytes(self._sse_line))
                self._sse_line.clear()
            self._dispatch_sse_event()
        else:
            self._owner._capture(self._request_id, bytes(self._captured))

    def _capture_sse_chunk(self, chunk: bytes) -> None:
        self._sse_line.extend(chunk)
        if len(self._sse_line) > MAX_MCP_CAPTURE_BYTES:
            self._sse_line.clear()
            self._sse_data.clear()
            return
        while b"\n" in self._sse_line:
            line, _, remainder = self._sse_line.partition(b"\n")
            self._sse_line = bytearray(remainder)
            self._consume_sse_line(line.rstrip(b"\r"))

    def _consume_sse_line(self, line: bytes) -> None:
        if not line:
            self._dispatch_sse_event()
        elif line.startswith(b"data:"):
            value = line[5:]
            self._sse_data.append(value[1:] if value.startswith(b" ") else value)

    def _dispatch_sse_event(self) -> None:
        if self._sse_data:
            payload = b"\n".join(self._sse_data)
            self._owner._capture(self._request_id, payload)
            self._sse_data.clear()


class SDKMCPDirectoryAdapter:
    """Concrete MCP directory adapter over the official Python SDK."""

    def __init__(self, provider: MCPConnectionProvider) -> None:
        self._provider = provider

    def lookup_service(self, scope: MCPRequestScope, service_id: str) -> MCPService | None:
        config = self._resolve(scope, service_id)
        if config is None:
            return None
        return MCPService(
            id=config.service_id,
            name=config.name,
            enabled=config.enabled,
            description=config.description,
            usage_instructions=config.usage_instructions,
            updated_at=config.updated_at,
        )

    def list_tools(
        self,
        scope: MCPRequestScope,
        service: MCPService,
        *,
        live: bool,
        cancellation_event: threading.Event | None = None,
    ) -> Sequence[MCPToolDefinition]:
        del live  # The catalog owns snapshots; this operation refreshes them on demand.
        config = self._resolve(scope, service.id)
        if config is None or not config.enabled:
            raise RuntimeError("MCP service is no longer available")
        async def list_all(session: ClientSession, initialize_result: Any) -> list[MCPToolDefinition]:
            definitions: list[MCPToolDefinition] = []
            cursor: str | None = None
            seen_cursors: set[str] = set()
            for _page_number in range(MAX_MCP_TOOL_LIST_PAGES):
                page = await session.list_tools(cursor=cursor)
                for tool in page.tools:
                    schema = tool.inputSchema
                    schema_bytes = json.dumps(
                        schema, ensure_ascii=False, separators=(",", ":"),
                    ).encode("utf-8")
                    if len(schema_bytes) > MAX_MCP_TOOL_SCHEMA_BYTES:
                        raise ValueError(
                            f"MCP tool {tool.name!r} input schema exceeds "
                            f"{MAX_MCP_TOOL_SCHEMA_BYTES} bytes"
                        )
                    definitions.append(MCPToolDefinition(
                        name=tool.name,
                        description=tool.description or "",
                        input_schema=schema,
                        annotations=_tool_annotations(getattr(tool, "annotations", None)),
                        server_instructions=getattr(initialize_result, "instructions", "") or "",
                    ))
                    if len(definitions) > MAX_MCP_TOOLS_PER_SERVICE:
                        raise ValueError(
                            f"MCP tools/list exceeded {MAX_MCP_TOOLS_PER_SERVICE} tools"
                        )
                next_cursor = page.nextCursor
                if not next_cursor:
                    return definitions
                if next_cursor in seen_cursors:
                    raise ValueError("MCP tools/list returned a repeated cursor")
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            raise ValueError(f"MCP tools/list exceeded {MAX_MCP_TOOL_LIST_PAGES} pages")

        definitions, _transport = _run_sdk_operation(
            config,
            cancellation_event,
            list_all,
        )
        return definitions

    def call_tool(
        self,
        scope: MCPRequestScope,
        target: MCPDirectoryTool,
        arguments: Mapping[str, Any],
        context: ToolCallContext,
    ) -> ToolResult:
        config = self._resolve(scope, target.service.id)
        if config is None or not config.enabled:
            return ToolResult(success=False, error="MCP service is no longer available")
        if context.cancellation_event is not None and context.cancellation_event.is_set():
            return ToolResult(success=False, error="operation cancelled")

        raw_numbers: dict[str, str] = {}
        sdk_arguments = _mark_decimal_numbers(arguments, raw_numbers)
        response, transport = _run_sdk_operation(
            config,
            context.cancellation_event,
            lambda session, _initialize: session.call_tool(
                target.definition.name,
                arguments=sdk_arguments,
                read_timeout_seconds=timedelta(seconds=config.timeout()),
            ),
            raw_numbers=raw_numbers,
        )
        raw_result = transport.call_response()
        result = _call_result_from_wire(raw_result) if raw_result is not None else _call_result_from_sdk(response)
        return normalize_call_result(config.name, result)

    def _resolve(self, scope: MCPRequestScope, service_id: str) -> MCPConnectionConfig | None:
        if scope.tenant_id <= 0 or not scope.principal or not service_id:
            return None
        config = self._provider.get_connection(scope, service_id)
        if config is not None and config.service_id != service_id:
            raise ValueError("MCP connection provider returned a mismatched service")
        return config


def _run_sdk_operation(
    config: MCPConnectionConfig,
    cancellation_event: threading.Event | None,
    operation: Callable[[ClientSession, Any], Any],
    *,
    raw_numbers: Mapping[str, str] | None = None,
) -> tuple[Any, SSRFAsyncHTTPTransport]:
    timeout = config.timeout()
    if config.transport_type == "stdio":
        raise ValueError("stdio MCP transport is disabled for security reasons")
    if config.transport_type not in ("http-streamable", "sse"):
        raise ValueError("unsupported MCP transport")
    if not config.url:
        raise ValueError("MCP service URL is required")
    validate_url_for_ssrf(config.url)
    headers = config.request_headers()
    safe_http = SSRFHTTPClient(HTTPClientConfig(
        timeout=timeout,
        same_origin_redirects_only=True,
        max_redirects=10,
    ))
    transport = SSRFAsyncHTTPTransport(
        safe_http, cancellation_event, raw_numbers=raw_numbers,
    )

    async def execute() -> Any:
        if config.transport_type == "http-streamable":
            async with httpx.AsyncClient(
                transport=transport,
                headers=headers,
                timeout=httpx.Timeout(timeout, read=timeout),
                follow_redirects=False,
            ) as client:
                async with streamable_http_client(config.url, http_client=client) as streams:
                    read_stream, write_stream, _get_session_id = streams
                    async with ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=timedelta(seconds=timeout),
                        client_info=Implementation(name="RAG_Agentic", version="0.1.0"),
                    ) as session:
                        initialized = await session.initialize()
                        return await operation(session, initialized)

        def client_factory(**kwargs: Any) -> httpx.AsyncClient:
            return httpx.AsyncClient(
                transport=transport,
                follow_redirects=False,
                trust_env=False,
                **kwargs,
            )

        async with sse_client(
            config.url,
            headers=headers,
            timeout=timeout,
            sse_read_timeout=timeout,
            httpx_client_factory=client_factory,
        ) as (read_stream, write_stream):
            async with ClientSession(
                read_stream,
                write_stream,
                read_timeout_seconds=timedelta(seconds=timeout),
                client_info=Implementation(name="RAG_Agentic", version="0.1.0"),
            ) as session:
                initialized = await session.initialize()
                return await operation(session, initialized)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        try:
            response = asyncio.run(execute())
        except BaseException as exc:
            _raise_if_authentication_error(exc)
            raise
    else:
        outcome: list[Any] = []
        failure: list[BaseException] = []

        def run_in_thread() -> None:
            try:
                outcome.append(asyncio.run(execute()))
            except BaseException as exc:
                failure.append(exc)

        worker = threading.Thread(target=run_in_thread, name="mcp-sdk-call", daemon=True)
        worker.start()
        worker.join()
        if failure:
            _raise_if_authentication_error(failure[0])
            raise failure[0]
        response = outcome[0]
    return response, transport


def _raise_if_authentication_error(error: BaseException) -> None:
    if isinstance(error, MCPAuthenticationRequired):
        raise error
    if _BASE_EXCEPTION_GROUP and isinstance(error, _BASE_EXCEPTION_GROUP):
        for nested in error.exceptions:
            try:
                _raise_if_authentication_error(nested)
            except MCPAuthenticationRequired as auth_error:
                raise auth_error from error
    if isinstance(error, httpx.HTTPStatusError) and error.response.status_code == 401:
        raise MCPAuthenticationRequired("MCP server rejected the configured credentials") from error


def _mark_decimal_numbers(value: Any, raw_numbers: dict[str, str]) -> Any:
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("MCP arguments cannot contain a non-finite number")
        marker = f"__mcp_number_{uuid4().hex}__"
        raw_numbers[marker] = str(value)
        return marker
    if isinstance(value, Mapping):
        return {key: _mark_decimal_numbers(item, raw_numbers) for key, item in value.items()}
    if isinstance(value, list):
        return [_mark_decimal_numbers(item, raw_numbers) for item in value]
    if isinstance(value, tuple):
        return [_mark_decimal_numbers(item, raw_numbers) for item in value]
    return value


def _tool_annotations(value: Any):
    if value is None:
        return None
    from rag_agentic.agent.mcp_risk import MCPToolAnnotations

    return MCPToolAnnotations(
        read_only_hint=_optional_bool(getattr(value, "readOnlyHint", None)),
        destructive_hint=_optional_bool(getattr(value, "destructiveHint", None)),
    )


def _optional_bool(value: Any) -> bool | None:
    return value if type(value) is bool else None


def _call_result_from_sdk(value: Any) -> MCPCallResult:
    return MCPCallResult(
        content=[_content_item(item) for item in value.content],
        structured_content=getattr(value, "structuredContent", None),
        is_error=bool(getattr(value, "isError", False)),
    )


def _call_result_from_wire(value: Mapping[str, Any]) -> MCPCallResult:
    return MCPCallResult(
        content=[_content_item(item) for item in value.get("content", []) if isinstance(item, Mapping)],
        structured_content=value.get("structuredContent"),
        is_error=value.get("isError", False) is True,
    )


def _content_item(value: Any) -> MCPContentItem:
    resource = getattr(value, "resource", None)
    if resource is None and isinstance(value, Mapping):
        resource = value.get("resource")
    get = value.get if isinstance(value, Mapping) else lambda key, default=None: getattr(value, key, default)
    resource_get = resource.get if isinstance(resource, Mapping) else lambda key, default=None: getattr(resource, key, default)
    return MCPContentItem(
        type=str(get("type", "unknown")),
        text=str(get("text", "") or resource_get("text", "") or ""),
        data=str(get("data", "") or resource_get("blob", "") or ""),
        mime_type=str(get("mimeType", "") or resource_get("mimeType", "") or ""),
        uri=str(get("uri", "") or resource_get("uri", "") or ""),
    )
