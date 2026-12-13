from rag_agentic.models.tool_policy import (
    SOURCE_KEY_SPACES,
    TOOL_HANDLE_POLICIES,
    has_tool_policy,
    source_argument_allowed,
    source_bare_text_allowed,
    source_compaction_allowed,
    source_output_allowed,
)


def test_every_declared_source_identifier_has_a_registration_space():
    for tool_name, policy in TOOL_HANDLE_POLICIES.items():
        assert policy.source_id_keys <= SOURCE_KEY_SPACES.keys(), tool_name
        assert not policy.source_text_keys & SOURCE_KEY_SPACES.keys(), tool_name


def test_tool_handle_policy_is_conservative_for_dynamic_and_unknown_tools():
    assert source_argument_allowed("read_document", "ID")
    assert source_bare_text_allowed("database_query", "SQL")
    assert source_output_allowed("read_document")
    assert source_compaction_allowed("read_skill")

    assert not source_argument_allowed("dynamic_mcp_search", "knowledge_id")
    assert not source_bare_text_allowed("unknown", "sql")
    assert not source_output_allowed("unknown")
    assert not source_compaction_allowed("call_mcp_tool")
    assert not has_tool_policy("dynamic_mcp_search")


def test_mcp_policy_only_names_bridge_routing_fields():
    directory = TOOL_HANDLE_POLICIES["discover_mcp_tools"]
    invocation = TOOL_HANDLE_POLICIES["call_mcp_tool"]

    assert directory.mcp_routing_key == "server_id"
    assert directory.mcp_directory_output and directory.opaque_output
    assert invocation.mcp_routing_key == "tool_ref"
    assert invocation.opaque_output
    assert invocation.source_id_keys == frozenset()
