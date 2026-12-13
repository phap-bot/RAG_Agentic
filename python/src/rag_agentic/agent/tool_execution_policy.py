"""Concurrency policy for model-issued tools.

This is the Python counterpart of
``internal/agent/tools/execution_policy.go``. Only explicit read-only built-ins
may share a concurrent batch; mutations, code execution, and unknown tools are
barriers so their effects stay ordered with the model's call list.
"""

from __future__ import annotations


CONCURRENT_READ_TOOLS = frozenset(
    {
        "search_knowledge",
        "read_document",
        "list_documents",
        "query_knowledge_graph",
        "search_conversations",
        "search_memory",
        "data_schema",
        "web_search",
        "web_fetch",
        "read_file",
        "list_sandbox_files",
        "wiki_search",
        "wiki_read_page",
        "wiki_read_issue",
    }
)


def can_run_concurrently(tool_name: str) -> bool:
    """Return true only for tools explicitly classified as safe reads."""
    return tool_name in CONCURRENT_READ_TOOLS
