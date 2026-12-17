"""Request-scoped model context boundary for model-facing identities.

The registry owns source, resource, issue, and MCP handles for one Agent turn.
Its decode order mirrors ``internal/modelcontext/registry.go`` so temporary
identities are resolved before tool execution or user-facing output.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from collections.abc import Sequence
from typing import Any

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import ChatResponse, LLMToolCall, Message
from rag_agentic.models.model_context import (
    ChunkReference,
    HandleTable,
    SourceRegistry,
    _rewrite_json_string_values,
)
from rag_agentic.models.model_context_stream import ModelContextStreamDecoder
from rag_agentic.models.mcp_sources import mcp_source_candidates
from rag_agentic.models.model_output import (
    failed_tool_text,
    output_files_prompt,
    render_tool_output,
)
from rag_agentic.models.resource_context import ResourceRegistry
from rag_agentic.models.tool_policy import (
    TOOL_HANDLE_POLICIES,
    source_argument_allowed,
    source_bare_text_allowed,
    source_compaction_allowed,
    source_output_allowed,
)


ARGUMENT_RESOLUTION_UNCHANGED = "unchanged"
ARGUMENT_RESOLUTION_RESOLVED = "resolved"
ARGUMENT_RESOLUTION_PARTIALLY_RESOLVED = "partially_resolved"
ARGUMENT_RESOLUTION_UNRESOLVED = "unresolved"
_ISSUE_HANDLE = re.compile(r"i[1-9][0-9]*")
_UUID_SHAPE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE | re.ASCII,
)
_MAX_LEAK_SAMPLES = 3
_RESOURCE_HANDLE_PROTOCOL_PROMPT = """

## Resource handle protocol (system-owned)
Some durable resources and high-entropy Wiki slugs are represented by request-local res://NNNN handles. Wiki issues may use iN handles.
- Copy supplied handles exactly in links, images, and tool arguments; they refer only to the supplied resource versions.
- For downloadable deliverables generated in the session workspace, use sandbox:<file name>; never reuse or invent a
  resource handle. This download convention does not apply to editing installed skill files."""


@dataclass(frozen=True, slots=True)
class IdentifierLeak:
    """UUID-shaped identifiers that remain in one encoded message field."""

    message_index: int
    role: str
    tool_name: str
    field: str
    registered: tuple[str, ...]
    unregistered: tuple[str, ...]


class ModelContextRegistry:
    """Own temporary model handles for one request/Agent execution."""

    def __init__(self, citations_enabled: bool = True) -> None:
        self.sources = SourceRegistry(citations_enabled=citations_enabled)
        self.resources = ResourceRegistry()
        self.issues = HandleTable("i", width=0, start=1)
        self.mcp_servers = HandleTable("ms", width=0, start=1)
        self.mcp_tools = HandleTable("mt", width=0, start=1)

    def register_chunk(self, reference: ChunkReference) -> str:
        return self.sources.register_chunk(reference)

    def register_context_chunk(self, reference: ChunkReference) -> str:
        return self.sources.register_context_chunk(reference)

    def register_document(self, durable_id: str) -> str:
        return self.sources.register_document(durable_id)

    def register_knowledge_base(self, durable_id: str) -> str:
        return self.sources.register_knowledge_base(durable_id)

    def register_web(self, raw_url: str, title: str = "") -> str:
        return self.sources.register_web(raw_url, title)

    def register_issue(self, durable_id: str) -> str:
        return self.issues.register(durable_id)

    def register_mcp_server(self, durable_id: str) -> str:
        return self.mcp_servers.register(durable_id)

    def register_mcp_tool(self, durable_ref: str) -> str:
        return self.mcp_tools.register(durable_ref)

    def protocol_prompt(self) -> str:
        """Return source, resource, and MCP handle instructions owned by runtime."""
        return (
            self.sources.protocol_prompt()
            + _RESOURCE_HANDLE_PROTOCOL_PROMPT
            + "\nMCP routing uses request-local msN server IDs and mtN tool references. "
            + "Copy them exactly from the directory or describe result; never invent them.\n"
        )

    def model_tool_result_for_tool(self, tool_name: str, result: ToolResult | None) -> str:
        """Build the model-facing tool observation without mutating stored results."""
        if result is None:
            return ""
        output = self.resources.encode_text(
            self._encode_tool_private_result(tool_name, result.output)
        )
        error = self.resources.encode_text(
            self._encode_tool_private_result(tool_name, result.error)
        )
        if source_output_allowed(tool_name):
            model_output = render_tool_output(
                self.sources, tool_name, result, output=output, error=error
            )
        elif result.success:
            model_output = output
        else:
            model_output = failed_tool_text(output, error)
        if source_compaction_allowed(tool_name):
            model_output = self.sources.compact_known_text(model_output)
        if (
            result.success
            and self.sources.citations_enabled
            and (tool_name == "call_mcp_tool" or tool_name.startswith("mcp_"))
        ):
            model_output += mcp_source_candidates(result.output, self.register_web)
        return self.resources.encode_text(model_output) + output_files_prompt(result)

    def tool_image_sources_note(self, result: ToolResult | None) -> str:
        """Map attached retrieval images to already registered chunk handles."""
        if result is None or not result.images or not result.data:
            return ""
        raw_ids = result.data.get("context_images")
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes, bytearray)):
            return ""
        ids = [value for value in raw_ids if isinstance(value, str)][: len(result.images)]
        if not ids:
            return ""
        lines = ["Retrieved image sources (image numbers are 1-based within this message):"]
        for index, chunk_id in enumerate(ids, start=1):
            handle, found = self.sources.chunk_handle(chunk_id)
            if found:
                lines.append(f"Image {index}: chunk {handle}.")
            else:
                lines.append(f"Image {index}: source unavailable; do not invent a citation.")
        return "\n\n" + "\n".join(lines)

    def encode_messages(self, messages: Sequence[Message]) -> list[Message]:
        """Encode a model-facing copy in resource-before-source order."""
        if not messages:
            return []
        encoded = self.resources.encode_messages(messages)
        for message in encoded:
            if message.role in {"system", "user"}:
                message.content = self._encode_mcp_routing_text(message.content)
            if message.role == "tool":
                message.content = self._encode_tool_private_result(
                    message.name, message.content
                )
        encoded = self.sources.encode_messages_with_policies(
            encoded, source_argument_allowed, source_output_allowed
        )
        for message in encoded:
            for call in message.tool_calls:
                self._encode_replayed_tool_policy(call)
        return encoded

    def decode_tool_calls(self, tool_calls: Sequence[LLMToolCall]) -> None:
        """Restore model handles, preserving original arguments and resolution evidence."""
        for call in tool_calls:
            if not call.model_arguments:
                call.model_arguments = call.function.arguments
        for call in tool_calls:
            self._normalize_web_fetch_items(call)
            self._normalize_mcp_arguments(call)
        self.resources.decode_tool_calls(tool_calls)
        self.sources.decode_tool_calls_with_policy(
            tool_calls, source_argument_allowed, source_bare_text_allowed
        )

        for call in tool_calls:
            self._decode_issue_arguments(call)
            decoded, unresolved_mcp = self._decode_mcp_arguments(
                call.function.name, call.function.arguments
            )
            call.function.arguments = decoded
            unresolved = self.resources.orphan_handles(decoded)
            unresolved.extend(
                self.sources.unresolved_tool_handles_with_policy(
                    call.function.name, decoded, source_argument_allowed
                )
            )
            unresolved.extend(self._unresolved_issue_handles(call))
            unresolved.extend(unresolved_mcp)
            call.unresolved_handles = sorted({value for value in unresolved if value})
            changed = not _json_equivalent(call.model_arguments, decoded)
            if changed and call.unresolved_handles:
                call.argument_resolution = ARGUMENT_RESOLUTION_PARTIALLY_RESOLVED
            elif call.unresolved_handles:
                call.argument_resolution = ARGUMENT_RESOLUTION_UNRESOLVED
            elif changed:
                call.argument_resolution = ARGUMENT_RESOLUTION_RESOLVED
            else:
                call.argument_resolution = ARGUMENT_RESOLUTION_UNCHANGED

    def decode_response(self, response: ChatResponse | None) -> None:
        if response is None:
            return
        response.content = self.decode_output_text(response.content)
        reasoning_before = response.reasoning_content
        response.reasoning_content = self.decode_output_text(reasoning_before)
        if response.reasoning_content != reasoning_before:
            signature = response.reasoning_signature
            prefix = "anthropic-messages:"
            if signature.startswith(prefix) and signature.removeprefix(prefix):
                response.reasoning_signature = ""
        self.decode_tool_calls(response.tool_calls)

    def decode_output_text(self, text: str) -> str:
        text = self.resources.decode_text(text)
        text = self.resources.strip_orphan_handles(text)
        text = self.sources.expand_text(text)
        text = self.sources.expand_handle_text(text)
        return self.mcp_tools.decode_known_text(
            self.mcp_servers.decode_known_text(self.issues.decode_known_text(text))
        )

    def stream_decoder(self) -> ModelContextStreamDecoder:
        return ModelContextStreamDecoder(
            sources=self.sources,
            resources=self.resources,
            issues=self.issues,
            mcp_servers=self.mcp_servers,
            mcp_tools=self.mcp_tools,
        )

    def orphan_resource_handles(self, decoded_text: str) -> list[str]:
        return self.resources.orphan_handles(decoded_text)

    def leaked_identifiers(self, messages: Sequence[Message]) -> list[IdentifierLeak]:
        """Find UUIDs surviving encoding; user-authored text is not inspected."""
        leaks: list[IdentifierLeak] = []
        for index, message in enumerate(messages):
            if message.role == "user":
                continue
            self._append_leak(
                leaks, index, message.role, message.name, "content", message.content
            )
            self._append_leak(
                leaks,
                index,
                message.role,
                message.name,
                "reasoning",
                message.reasoning_content,
            )
            for part in message.multi_content:
                if part.type == "text":
                    self._append_leak(
                        leaks, index, message.role, message.name, "multi_content", part.text
                    )
            for call in message.tool_calls:
                self._append_leak(
                    leaks,
                    index,
                    message.role,
                    call.function.name,
                    "tool_call_arguments",
                    call.function.arguments,
                )
        return leaks

    def _append_leak(
        self,
        leaks: list[IdentifierLeak],
        index: int,
        role: str,
        tool_name: str,
        field_name: str,
        text: str,
    ) -> None:
        if not text:
            return
        matches: dict[str, str] = {}
        for match in _UUID_SHAPE.findall(text):
            matches.setdefault(match.casefold(), match)
        if not matches:
            return
        registered: list[str] = []
        unregistered: list[str] = []
        for value in matches.values():
            (registered if self._knows_durable(value) else unregistered).append(value)
        leaks.append(
            IdentifierLeak(
                message_index=index,
                role=role,
                tool_name=tool_name,
                field=field_name,
                registered=tuple(sorted(registered)),
                unregistered=tuple(sorted(unregistered)),
            )
        )

    def _knows_durable(self, value: str) -> bool:
        if self.sources.handle_for_durable(value)[1]:
            return True
        return any(
            table.handle(value)[1]
            for table in (self.issues, self.mcp_servers, self.mcp_tools)
        )

    def _mcp_route(self, tool_name: str) -> tuple[str, HandleTable | None]:
        policy = TOOL_HANDLE_POLICIES.get(tool_name)
        key = policy.mcp_routing_key if policy is not None else ""
        if key == "server_id":
            return key, self.mcp_servers
        if key == "tool_ref":
            return key, self.mcp_tools
        return "", None

    @staticmethod
    def _rewrite_object_field(raw: str, key: str, rewrite) -> str:
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return raw
        if not isinstance(value, dict) or not isinstance(value.get(key), str):
            return raw
        previous = value[key]
        value[key] = rewrite(previous)
        if value[key] == previous:
            return raw
        return _encode_json(value)

    @staticmethod
    def _mcp_handle_shape(value: str, table: HandleTable) -> bool:
        prefix = table._table.prefix
        suffix = value.removeprefix(prefix)
        return value.startswith(prefix) and bool(suffix) and suffix.isascii() and suffix.isdigit()

    def _decode_mcp_arguments(self, tool_name: str, raw: str) -> tuple[str, list[str]]:
        key, table = self._mcp_route(tool_name)
        if table is None:
            return raw, []
        unresolved: list[str] = []

        def decode(handle: str) -> str:
            if not self._mcp_handle_shape(handle, table):
                return handle
            durable, found = table.resolve(handle)
            if found:
                return durable
            unresolved.append(handle)
            return handle

        return self._rewrite_object_field(raw, key, decode), unresolved

    def _decode_issue_arguments(self, call: LLMToolCall) -> None:
        policy = TOOL_HANDLE_POLICIES.get(call.function.name)
        if policy is None or not policy.decoded_issue_id_keys:
            return

        def decode(key: str, value: str) -> str:
            value = value.strip()
            if key in policy.decoded_issue_id_keys and _ISSUE_HANDLE.fullmatch(value):
                durable, found = self.issues.resolve(value)
                if found:
                    return durable
            return value

        call.function.arguments = _rewrite_json_string_values(call.function.arguments, decode)

    def _unresolved_issue_handles(self, call: LLMToolCall) -> list[str]:
        policy = TOOL_HANDLE_POLICIES.get(call.function.name)
        if policy is None or not policy.decoded_issue_id_keys:
            return []
        try:
            value = json.loads(call.function.arguments)
        except (json.JSONDecodeError, TypeError):
            return []
        unresolved: set[str] = set()

        def visit(key: str, item: Any) -> None:
            if isinstance(item, str):
                handle = item.strip()
                if key in policy.decoded_issue_id_keys and _ISSUE_HANDLE.fullmatch(handle):
                    _durable, found = self.issues.resolve(handle)
                    if not found:
                        unresolved.add(handle)
            elif isinstance(item, list):
                for child in item:
                    visit(key, child)
            elif isinstance(item, dict):
                for child_key, child in item.items():
                    visit(child_key.lower(), child)

        visit("", value)
        return sorted(unresolved)

    def _normalize_web_fetch_items(self, call: LLMToolCall) -> None:
        if call.function.name != "web_fetch":
            return
        try:
            envelope = json.loads(call.function.arguments)
            wrapped = envelope.get("items") if isinstance(envelope, dict) else None
            items = json.loads(wrapped) if isinstance(wrapped, str) else None
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(items, list) or not items:
            return
        envelope["items"] = items
        call.function.arguments = _encode_json(envelope)

    def _normalize_mcp_arguments(self, call: LLMToolCall) -> None:
        if call.function.name != "call_mcp_tool":
            return
        try:
            envelope = json.loads(call.function.arguments)
            wrapped = envelope.get("arguments") if isinstance(envelope, dict) else None
            arguments = json.loads(wrapped) if isinstance(wrapped, str) else None
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(arguments, dict):
            return
        envelope["arguments"] = arguments
        call.function.arguments = _encode_json(envelope)

    def _encode_replayed_tool_policy(self, call) -> None:
        policy = TOOL_HANDLE_POLICIES.get(call.function.name)
        if policy is None:
            return
        route_key, table = self._mcp_route(call.function.name)
        if table is not None:
            call.function.arguments = self._rewrite_object_field(
                call.function.arguments,
                route_key,
                lambda value: table.handle(value)[0],
            )

        def rewrite(key: str, value: str) -> str:
            if key in policy.source_text_keys:
                return self.sources.compact_known_text(value)
            if key in policy.decoded_issue_id_keys:
                return self.issues.encode_known_text(value)
            return value

        call.function.arguments = _rewrite_json_string_values(call.function.arguments, rewrite)

    def _encode_mcp_routing_text(self, text: str) -> str:
        for pair in self.mcp_servers._table.pairs():
            text = text.replace(
                "server_id=" + json.dumps(pair.value, ensure_ascii=False),
                "server_id=" + json.dumps(pair.handle, ensure_ascii=False),
            )
        return text

    def _encode_tool_private_result(self, tool_name: str, output: str) -> str:
        if not output:
            return output
        policy = TOOL_HANDLE_POLICIES.get(tool_name)
        if policy is None:
            return output
        if policy.mcp_directory_output:
            output = self._encode_mcp_directory(output)
        if policy.encoded_issue_id_keys:
            def encode_issue(key: str, value: str) -> str:
                value = value.strip()
                if key not in policy.encoded_issue_id_keys or not value:
                    return value
                if _ISSUE_HANDLE.fullmatch(value):
                    return value
                return self.issues.register(value)

            output = _rewrite_json_string_values(output, encode_issue)
        if policy.encode_known_issue_ids:
            output = self.issues.encode_known_text(output)
        return output

    def _encode_mcp_directory(self, output: str) -> str:
        try:
            value = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            return self.mcp_tools.encode_known_text(
                self.mcp_servers.encode_known_text(output)
            )
        if not isinstance(value, dict):
            return output
        for collection, key, table in (
            ("servers", "server_id", self.mcp_servers),
            ("tools", "tool_ref", self.mcp_tools),
        ):
            rows = value.get(collection)
            if not isinstance(rows, list):
                continue
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get(key), str):
                    continue
                identity = row[key]
                if not self._mcp_handle_shape(identity, table):
                    row[key] = table.register(identity)
        return self.mcp_tools.encode_known_text(
            self.mcp_servers.encode_known_text(_encode_json(value))
        )


def _encode_json(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return encoded.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")


def summarize_leaks(leaks: Sequence[IdentifierLeak]) -> str:
    """Format leak origins/counts without logging full prompts or tool payloads."""
    lines: list[str] = []
    for leak in leaks:
        origin = leak.role + ("/" + leak.tool_name if leak.tool_name else "")
        lines.append(
            f"message[{leak.message_index}] {origin} {leak.field}: "
            f"{len(leak.registered)} registered {_sample_ids(leak.registered)}, "
            f"{len(leak.unregistered)} unregistered {_sample_ids(leak.unregistered)}"
        )
    return "; ".join(lines)


def _sample_ids(values: Sequence[str]) -> str:
    if not values:
        return "[]"
    if len(values) > _MAX_LEAK_SAMPLES:
        return "[" + " ".join(values[:_MAX_LEAK_SAMPLES]) + " ...]"
    return "[" + " ".join(values) + "]"


def _json_equivalent(left: str, right: str) -> bool:
    try:
        left_value, right_value = json.loads(left), json.loads(right)
    except (json.JSONDecodeError, TypeError):
        return left == right

    def equivalent(a: Any, b: Any) -> bool:
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(equivalent(a[key], b[key]) for key in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
        return a == b

    return equivalent(left_value, right_value)
