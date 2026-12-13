from rag_agentic.models.api import ChatResponse, FunctionCall, LLMToolCall, Message, ToolCall
from rag_agentic.models.model_context import ChunkReference
from rag_agentic.models.model_context_registry import (
    ARGUMENT_RESOLUTION_PARTIALLY_RESOLVED,
    ARGUMENT_RESOLUTION_RESOLVED,
    ARGUMENT_RESOLUTION_UNCHANGED,
    ARGUMENT_RESOLUTION_UNRESOLVED,
    ModelContextRegistry,
)


def _call(name: str, arguments: str) -> LLMToolCall:
    return LLMToolCall(function=FunctionCall(name=name, arguments=arguments))


def test_registry_decodes_resource_source_issue_and_mcp_arguments():
    registry = ModelContextRegistry(citations_enabled=False)
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    registry.resources.encode_text(resource)
    registry.register_document("doc-real")
    registry.register_web("https://example.com/page", "Example")
    registry.register_issue("issue-real")
    registry.register_mcp_server("server-real")
    registry.register_mcp_tool("tool-real")
    calls = [
        _call("read_document", '{"id":"doc://1","image":"res://0001"}'),
        _call("web_fetch", r'{"items":"[{\"url\":\"url://1\"}]"}'),
        _call("wiki_update_issue", '{"issue_id":"i1","status":"closed"}'),
        _call("call_mcp_tool", '{"tool_ref":"mt1","arguments":"{\\"q\\":\\"hello\\"}"}'),
    ]
    originals = [call.function.arguments for call in calls]

    registry.decode_tool_calls(calls)

    assert calls[0].model_arguments == originals[0]
    assert calls[0].function.arguments == f'{{"id":"doc-real","image":"{resource}"}}'
    assert calls[1].function.arguments == '{"items":[{"url":"https://example.com/page"}]}'
    assert calls[2].function.arguments == '{"issue_id":"issue-real","status":"closed"}'
    assert calls[3].function.arguments == '{"arguments":{"q":"hello"},"tool_ref":"tool-real"}'
    assert all(call.argument_resolution == ARGUMENT_RESOLUTION_RESOLVED for call in calls)
    assert all(call.unresolved_handles == [] for call in calls)


def test_registry_classifies_partial_unresolved_and_unchanged_calls():
    registry = ModelContextRegistry(citations_enabled=False)
    registry.register_knowledge_base("kb-real")
    calls = [
        _call(
            "search_knowledge",
            '{"knowledge_base_ids":["kb://1","kb://99"],"image":"res://0099"}',
        ),
        _call("wiki_update_issue", '{"issue_id":"i99"}'),
        _call("search_memory", '{"query":"ordinary text"}'),
        _call("call_mcp_tool", '{"tool_ref":"mt99","arguments":{}}'),
    ]

    registry.decode_tool_calls(calls)

    assert calls[0].argument_resolution == ARGUMENT_RESOLUTION_PARTIALLY_RESOLVED
    assert calls[0].unresolved_handles == ["kb://99", "res://0099"]
    assert calls[1].argument_resolution == ARGUMENT_RESOLUTION_UNRESOLVED
    assert calls[1].unresolved_handles == ["i99"]
    assert calls[2].argument_resolution == ARGUMENT_RESOLUTION_UNCHANGED
    assert calls[2].unresolved_handles == []
    assert calls[3].argument_resolution == ARGUMENT_RESOLUTION_UNRESOLVED
    assert calls[3].unresolved_handles == ["mt99"]


def test_registry_encodes_request_messages_in_resource_then_source_order():
    registry = ModelContextRegistry(citations_enabled=False)
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    registry.resources.encode_text(resource)
    registry.register_document("doc-real")
    registry.register_issue("issue-real")
    registry.register_mcp_server("server-real")
    registry.register_mcp_tool("tool-real")
    messages = [
        Message(role="system", content='Route server_id="server-real"'),
        Message(role="user", content=f"Open {resource}"),
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    function=FunctionCall(name="read_document", arguments='{"id":"doc-real"}')
                ),
                ToolCall(
                    function=FunctionCall(
                        name="wiki_update_issue", arguments='{"issue_id":"issue-real"}'
                    )
                ),
                ToolCall(
                    function=FunctionCall(name="call_mcp_tool", arguments='{"tool_ref":"tool-real"}')
                ),
            ],
        ),
    ]

    encoded = registry.encode_messages(messages)

    assert encoded[0].content == 'Route server_id="ms1"'
    assert encoded[1].content == "Open res://0001"
    assert encoded[2].tool_calls[0].function.arguments == '{"id":"doc://1"}'
    assert encoded[2].tool_calls[1].function.arguments == '{"issue_id":"i1"}'
    assert encoded[2].tool_calls[2].function.arguments == '{"tool_ref":"mt1"}'
    assert messages[1].content == f"Open {resource}"
    assert messages[2].tool_calls[0].function.arguments == '{"id":"doc-real"}'


def test_registry_decodes_response_text_and_invalidates_changed_anthropic_signature():
    registry = ModelContextRegistry()
    registry.register_document("doc-real")
    registry.register_chunk(ChunkReference(chunk_id="chunk-real", document_title="Doc"))
    response = ChatResponse(
        content='Evidence <ref id="chunk://1"/>',
        reasoning_content="Reviewed doc://1",
        reasoning_signature="anthropic-messages:signature",
    )

    registry.decode_response(response)

    assert response.content == 'Evidence <kb doc="Doc" chunk_id="chunk-real" />'
    assert response.reasoning_content == "Reviewed weknora://doc/doc-real"
    assert response.reasoning_signature == ""


def test_registry_protocol_prompt_covers_citation_resource_and_mcp_handles():
    enabled = ModelContextRegistry().protocol_prompt()
    disabled = ModelContextRegistry(citations_enabled=False).protocol_prompt()

    assert 'Cite a knowledge chunk with exactly <ref id="chunk://N"/>' in enabled
    assert "request-local res://NNNN handles" in enabled
    assert "request-local msN server IDs and mtN tool references" in enabled
    assert "Source citations are disabled" in disabled
    assert "downloadable deliverables" in disabled
    assert "a URL explicitly requested by the user" in disabled
