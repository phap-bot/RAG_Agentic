from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    MessageContentPart,
    ToolCall,
)
from rag_agentic.models.model_context import ChunkReference
from rag_agentic.models.model_context_registry import (
    ARGUMENT_RESOLUTION_PARTIALLY_RESOLVED,
    ARGUMENT_RESOLUTION_RESOLVED,
    ARGUMENT_RESOLUTION_UNCHANGED,
    ARGUMENT_RESOLUTION_UNRESOLVED,
    IdentifierLeak,
    ModelContextRegistry,
    summarize_leaks,
)


def _call(name: str, arguments: str) -> LLMToolCall:
    return LLMToolCall(function=FunctionCall(name=name, arguments=arguments))


_LEAK_DOC_ID = "3f1c2a8e-0000-4000-8000-000000000001"
_LEAK_CHUNK_ID = "3f1c2a8e-0000-4000-8000-000000000002"
_LEAK_RAW_ID = "3f1c2a8e-0000-4000-8000-0000000000ff"


def test_leaked_identifiers_ignores_encoded_handles_and_user_text():
    registry = ModelContextRegistry()
    registry.register_chunk(
        ChunkReference(
            chunk_id=_LEAK_CHUNK_ID,
            knowledge_id=_LEAK_DOC_ID,
            knowledge_base_id="kb-1",
        )
    )
    encoded = registry.encode_messages(
        [
            Message(role="user", content="look at " + _LEAK_RAW_ID + " please"),
            Message(
                role="assistant",
                content=f'<kb doc="{_LEAK_DOC_ID}" chunk_id="{_LEAK_CHUNK_ID}" kb_id="kb-1"/>',
            ),
        ]
    )

    assert registry.leaked_identifiers(encoded) == []


def test_leaked_identifiers_classifies_registered_fields_and_summarizes_safely():
    registry = ModelContextRegistry()
    registry.register_document(_LEAK_DOC_ID)
    messages = [
        Message(role="user", content=_LEAK_RAW_ID),
        Message(
            role="tool",
            name="shell_exec",
            content=f"wrote summary/{_LEAK_RAW_ID} and {_LEAK_RAW_ID.upper()}",
        ),
        Message(
            role="assistant",
            content=f"Document {_LEAK_DOC_ID} is relevant.",
            tool_calls=[
                ToolCall(
                    function=FunctionCall(
                        name="wiki_write_page",
                        arguments=f'{{"source_refs":["{_LEAK_DOC_ID}|T"]}}',
                    )
                )
            ],
        ),
        Message(
            role="assistant",
            multi_content=[MessageContentPart(type="text", text="see " + _LEAK_RAW_ID)],
        ),
    ]

    leaks = registry.leaked_identifiers(messages)

    assert len(leaks) == 4
    assert leaks[0].role == "tool"
    assert leaks[0].tool_name == "shell_exec"
    assert leaks[0].field == "content"
    assert leaks[0].registered == ()
    assert leaks[0].unregistered == (_LEAK_RAW_ID,)
    assert leaks[1].field == "content"
    assert leaks[1].registered == (_LEAK_DOC_ID,)
    assert leaks[1].unregistered == ()
    assert leaks[2].field == "tool_call_arguments"
    assert leaks[2].tool_name == "wiki_write_page"
    assert leaks[2].registered == (_LEAK_DOC_ID,)
    assert leaks[3].field == "multi_content"

    summary = summarize_leaks(leaks)
    assert f"message[1] tool/shell_exec content: 0 registered [], 1 unregistered [{_LEAK_RAW_ID}]" in summary
    assert f"message[2] assistant content: 1 registered [{_LEAK_DOC_ID}], 0 unregistered []" in summary
    assert "message[2] assistant/wiki_write_page tool_call_arguments" in summary
    assert _LEAK_RAW_ID in summary
    assert "wrote summary/" not in summary


def test_leak_scanner_ignores_handles_and_partial_uuid_shapes():
    registry = ModelContextRegistry()

    leaks = registry.leaked_identifiers(
        [
            Message(
                role="assistant",
                content=(
                    "chunk://1 doc://2 kb://3 url://4 res://0001 i1 "
                    "k_3f1c2a8e_0000_4000_8000_000000000001"
                ),
            ),
            Message(role="tool", name="x", content="3f1c2a8e-0000-4000-8000-00000000000"),
        ]
    )

    assert leaks == []
    assert summarize_leaks([]) == ""


def test_summarize_leaks_truncates_identifier_samples():
    leak = IdentifierLeak(
        message_index=0,
        role="assistant",
        tool_name="",
        field="content",
        registered=("a", "b", "c", "d"),
        unregistered=(),
    )

    assert summarize_leaks([leak]) == (
        "message[0] assistant content: 4 registered [a b c ...], 0 unregistered []"
    )


def test_leak_scanner_classifies_registered_issue_and_mcp_identifiers_in_reasoning():
    registry = ModelContextRegistry()
    issue_id = "3f1c2a8e-0000-4000-8000-000000000011"
    server_id = "3f1c2a8e-0000-4000-8000-000000000012"
    tool_ref = "3f1c2a8e-0000-4000-8000-000000000013"
    registry.register_issue(issue_id)
    registry.register_mcp_server(server_id)
    registry.register_mcp_tool(tool_ref)

    leaks = registry.leaked_identifiers(
        [
            Message(
                role="assistant",
                reasoning_content=f"{tool_ref} {issue_id} {server_id}",
            )
        ]
    )

    assert len(leaks) == 1
    assert leaks[0].field == "reasoning"
    assert leaks[0].registered == tuple(sorted((issue_id, server_id, tool_ref)))
    assert leaks[0].unregistered == ()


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
