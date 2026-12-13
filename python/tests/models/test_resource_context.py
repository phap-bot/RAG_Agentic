from rag_agentic.models.api import (
    FunctionCall,
    LLMToolCall,
    Message,
    MessageContentPart,
    ToolCall,
)
from rag_agentic.models.resource_context import (
    OrphanResourceStreamFilter,
    ResourceRegistry,
    ResourceStreamDecoder,
)


def test_resource_registry_round_trips_and_deduplicates_durable_refs():
    registry = ResourceRegistry()
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    summary = "summary/07a20bb1-a662-47cf-9929-06fb5d5b5b5e"

    encoded = registry.encode_text(f"![image]({resource}) and {resource}; [[{summary}|Summary]]")

    assert encoded == "![image](res://0001) and res://0001; [[res://0002|Summary]]"
    assert registry.decode_text(encoded) == (
        f"![image]({resource}) and {resource}; [[{summary}|Summary]]"
    )
    assert registry.encode_text(summary) == "res://0002"


def test_resource_registry_supports_legacy_refs_and_leaves_entity_slugs():
    registry = ResourceRegistry()
    legacy = "storage://bucket/local://10000/exports/image.png"
    entity = "[[entity/weknora-error-log|Error log]]"

    assert registry.encode_text(f"![image]({legacy}) {entity}") == (
        "![image](res://0001) " + entity
    )
    assert registry.decode_text("![image](res://0001)") == f"![image]({legacy})"


def test_resource_stream_decoder_restores_alias_at_every_split():
    registry = ResourceRegistry()
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    assert registry.encode_text(resource) == "res://0001"
    text = "before res://0001 after"

    for split in range(len(text) + 1):
        decoder = ResourceStreamDecoder(registry)
        actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
        assert actual == f"before {resource} after", f"split at {split}"


def test_resource_registry_reports_distinct_orphan_handles():
    registry = ResourceRegistry()
    known = "resource://AbCdEfGhIjKlMnOpQrStUv"
    registry.encode_text(known)

    assert registry.orphan_handles("res://0001 and res://0099 and res://0099") == [
        "res://0099"
    ]
    assert registry.strip_orphan_handles("broken res://1") == "broken "
    assert registry.orphan_handles("res://0001") == []


def test_resource_registry_encodes_message_copies_and_tool_arguments():
    registry = ResourceRegistry()
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    messages = [
        Message(
            role="assistant",
            content=f"see {resource}",
            reasoning_content=f"thinking about {resource}",
            reasoning_signature="anthropic-messages:signature",
            multi_content=[MessageContentPart(type="text", text=f"part {resource}")],
            tool_calls=[
                ToolCall(
                    function=FunctionCall(name="save", arguments=f'{{"path":"{resource}"}}')
                )
            ],
            images=[resource],
        )
    ]

    encoded = registry.encode_messages(messages)

    assert encoded[0].content == "see res://0001"
    assert encoded[0].reasoning_content == "thinking about res://0001"
    assert encoded[0].reasoning_signature == ""
    assert encoded[0].multi_content[0].text == "part res://0001"
    assert encoded[0].tool_calls[0].function.arguments == '{"path":"res://0001"}'
    assert encoded[0].images == [resource]
    assert messages[0].content == f"see {resource}"
    assert messages[0].reasoning_signature == "anthropic-messages:signature"

    response_call = LLMToolCall(
        function=FunctionCall(name="save", arguments='{"path":"res://0001"}')
    )
    registry.decode_tool_calls([response_call])
    assert response_call.function.arguments == f'{{"path":"{resource}"}}'


def test_resource_registry_keeps_unmodified_and_gemini_reasoning_signatures():
    registry = ResourceRegistry()
    resource = "resource://AbCdEfGhIjKlMnOpQrStUv"
    messages = [
        Message(
            role="assistant",
            reasoning_content="ordinary reasoning",
            reasoning_signature="anthropic-messages:untouched",
        ),
        Message(
            role="assistant",
            reasoning_content=f"thinking about {resource}",
            reasoning_signature="google-generative-ai:thought-signature",
        ),
    ]

    encoded = registry.encode_messages(messages)

    assert encoded[0].reasoning_signature == "anthropic-messages:untouched"
    assert encoded[1].reasoning_content == "thinking about res://0001"
    assert encoded[1].reasoning_signature == "google-generative-ai:thought-signature"


def test_resource_stream_flush_preserves_ordinary_partial_words():
    registry = ResourceRegistry()
    decoder = ResourceStreamDecoder(registry)

    assert decoder.feed("see re") + decoder.flush() == "see re"
    assert decoder.feed("unfinished res://") + decoder.flush() == "unfinished res://"


def test_orphan_filter_hides_split_unknown_handles_and_preserves_prose():
    text = "broken res://0099; ordinary res"
    for split in range(len(text) + 1):
        decoder = OrphanResourceStreamFilter()
        actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
        assert actual == "broken ; ordinary res", f"split at {split}"

    decoder = OrphanResourceStreamFilter()
    assert decoder.feed("broken res://") + decoder.flush() == "broken "
    decoder = OrphanResourceStreamFilter()
    assert decoder.feed("partial res:/") + decoder.flush() == "partial "
