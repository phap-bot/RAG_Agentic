from rag_agentic.transport.mcp_ask import ASK_TOOL_NAME, ask_tool_definition


def test_ask_tool_requires_question_and_marks_side_effects():
    tool = ask_tool_definition()

    assert tool.name == ASK_TOOL_NAME == "ask"
    assert tool.inputSchema["required"] == ["question"]
    assert tool.inputSchema["properties"]["knowledge_base_ids"]["items"]["type"] == "string"
    assert tool.annotations.readOnlyHint is False
