"""Declarative model-handle policy for built-in tools.

Field names alone do not grant permission to interpret identifiers. Dynamic MCP
tools stay opaque unless their built-in bridge envelope explicitly opts in.
Ported from ``internal/modelcontext/tool_policy.go``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class ToolHandlePolicy:
    mcp_routing_key: str = ""
    mcp_directory_output: bool = False
    opaque_output: bool = False
    source_id_keys: frozenset[str] = frozenset()
    source_text_keys: frozenset[str] = frozenset()
    source_output: bool = False
    decoded_issue_id_keys: frozenset[str] = frozenset()
    encoded_issue_id_keys: frozenset[str] = frozenset()
    encode_known_issue_ids: bool = False


def _policy(
    *,
    mcp_routing_key: str = "",
    mcp_directory_output: bool = False,
    opaque_output: bool = False,
    source_id_keys: tuple[str, ...] = (),
    source_text_keys: tuple[str, ...] = (),
    source_output: bool = False,
    decoded_issue_id_keys: tuple[str, ...] = (),
    encoded_issue_id_keys: tuple[str, ...] = (),
    encode_known_issue_ids: bool = False,
) -> ToolHandlePolicy:
    return ToolHandlePolicy(
        mcp_routing_key=mcp_routing_key,
        mcp_directory_output=mcp_directory_output,
        opaque_output=opaque_output,
        source_id_keys=frozenset(source_id_keys),
        source_text_keys=frozenset(source_text_keys),
        source_output=source_output,
        decoded_issue_id_keys=frozenset(decoded_issue_id_keys),
        encoded_issue_id_keys=frozenset(encoded_issue_id_keys),
        encode_known_issue_ids=encode_known_issue_ids,
    )


_policies = {
    "discover_mcp_tools": _policy(
        opaque_output=True, mcp_routing_key="server_id", mcp_directory_output=True
    ),
    "call_mcp_tool": _policy(opaque_output=True, mcp_routing_key="tool_ref"),
    "read_file": _policy(),
    "search_knowledge": _policy(source_id_keys=("knowledge_base_ids",), source_output=True),
    "read_document": _policy(source_id_keys=("id",), source_output=True),
    "list_documents": _policy(source_id_keys=("knowledge_base_id",), source_output=True),
    "knowledge_search": _policy(source_id_keys=("knowledge_base_ids",), source_output=True),
    "grep_chunks": _policy(source_output=True),
    "list_knowledge_chunks": _policy(
        source_id_keys=("knowledge_id", "faq_id", "chunk_id"), source_output=True
    ),
    "get_document_info": _policy(
        source_id_keys=("knowledge_ids", "faq_ids"), source_output=True
    ),
    "search_conversations": _policy(),
    "search_memory": _policy(),
    "query_knowledge_graph": _policy(
        source_id_keys=("knowledge_base_ids",), source_output=True
    ),
    "database_query": _policy(source_text_keys=("sql",), source_output=True),
    "data_analysis": _policy(source_id_keys=("knowledge_id",)),
    "data_schema": _policy(source_id_keys=("knowledge_id",)),
    "web_fetch": _policy(source_id_keys=("url", "urls"), source_output=True),
    "web_search": _policy(source_output=True),
    "wiki_read_page": _policy(source_output=True),
    "wiki_read_source_doc": _policy(source_id_keys=("knowledge_id",), source_output=True),
    "wiki_write_page": _policy(source_id_keys=("knowledge_base_id", "source_refs")),
    "wiki_replace_text": _policy(source_id_keys=("knowledge_base_id", "source_refs")),
    "wiki_flag_issue": _policy(
        source_id_keys=("knowledge_base_id", "suspected_knowledge_ids")
    ),
    "wiki_search": _policy(
        source_id_keys=("knowledge_base_id", "knowledge_base_ids"), source_output=True
    ),
    "wiki_read_issue": _policy(
        decoded_issue_id_keys=("issue_id",),
        encoded_issue_id_keys=("id",),
        encode_known_issue_ids=True,
        source_output=True,
    ),
    "wiki_update_issue": _policy(
        decoded_issue_id_keys=("issue_id",), encode_known_issue_ids=True
    ),
    "search_weknora_docs": _policy(),
    "read_weknora_doc": _policy(),
    "find_operations": _policy(),
    "run_operation": _policy(
        source_id_keys=(
            "knowledge_base_id",
            "knowledge_base_ids",
            "source_knowledge_base_id",
            "knowledge_id",
            "knowledge_ids",
        ),
        decoded_issue_id_keys=("issue_id",),
        encoded_issue_id_keys=("issue_id",),
        encode_known_issue_ids=True,
        source_output=True,
    ),
    "spawn_agent": _policy(),
    "list_agents": _policy(),
    "send_message": _policy(),
    "followup_task": _policy(),
    "interrupt_agent": _policy(),
    "wait_agent": _policy(),
    "open_page": _policy(
        source_id_keys=("knowledge_base_id", "knowledge_id"), source_output=True
    ),
    "view_page": _policy(
        source_id_keys=("knowledge_base_id", "knowledge_id"), source_output=True
    ),
    "wiki_rename_page": _policy(source_id_keys=("knowledge_base_id",), source_output=True),
    "wiki_delete_page": _policy(source_id_keys=("knowledge_base_id",), source_output=True),
    "thinking": _policy(),
    "todo_write": _policy(),
    "ask_user": _policy(),
    "read_page": _policy(),
    "select_tab": _policy(),
    "fill_page": _policy(),
    "read_skill": _policy(),
    "execute_skill_script": _policy(),
    "shell_exec": _policy(),
    "shell_exec_async": _policy(),
    "list_sandbox_files": _policy(),
    "read_sandbox_file": _policy(),
    "write_sandbox_file": _policy(),
    "edit_sandbox_file": _policy(),
    "write_skill_file": _policy(),
    "edit_skill_file": _policy(),
    "work_wait": _policy(),
    "work_cancel": _policy(),
}
TOOL_HANDLE_POLICIES: Mapping[str, ToolHandlePolicy] = MappingProxyType(_policies)


SOURCE_KEY_SPACES: Mapping[str, str] = MappingProxyType(
    {
        "chunk_id": "chunk",
        "faq_id": "chunk",
        "chunk_ids": "chunk",
        "faq_ids": "chunk",
        "knowledge_id": "document",
        "knowledge_ids": "document",
        "suspected_knowledge_ids": "document",
        "source_refs": "document_ref",
        "knowledge_base": "knowledge_base",
        "knowledge_base_id": "knowledge_base",
        "knowledge_base_ids": "knowledge_base",
        "kb_id": "knowledge_base",
        "kb_ids": "knowledge_base",
        "source_knowledge_base_id": "knowledge_base",
        "url": "web",
        "urls": "web",
        "id": "any_source",
    }
)


def has_tool_policy(tool_name: str) -> bool:
    """Return whether a built-in tool explicitly declares handle semantics."""
    return tool_name in TOOL_HANDLE_POLICIES


def source_argument_allowed(tool_name: str, key: str) -> bool:
    policy = TOOL_HANDLE_POLICIES.get(tool_name)
    return policy is not None and key.lower() in policy.source_id_keys


def source_bare_text_allowed(tool_name: str, key: str) -> bool:
    policy = TOOL_HANDLE_POLICIES.get(tool_name)
    return policy is not None and key.lower() in policy.source_text_keys


def source_output_allowed(tool_name: str) -> bool:
    if not tool_name:
        return True
    policy = TOOL_HANDLE_POLICIES.get(tool_name)
    return policy is not None and policy.source_output


def source_compaction_allowed(tool_name: str) -> bool:
    if not tool_name:
        return True
    policy = TOOL_HANDLE_POLICIES.get(tool_name)
    return policy is not None and not policy.opaque_output
