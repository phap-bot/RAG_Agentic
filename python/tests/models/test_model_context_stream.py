from rag_agentic.models.model_context import (
    ChunkReference,
    HandleTable,
    SourceRegistry,
    SourceTextStreamDecoder,
)
from rag_agentic.models.model_context_stream import ModelContextStreamDecoder
from rag_agentic.models.resource_context import ResourceRegistry


def _make_decoder() -> ModelContextStreamDecoder:
    sources = SourceRegistry()
    sources.register_chunk(ChunkReference(chunk_id="chunk-a", document_title="Doc"))
    sources.register_knowledge_base("kb-durable")
    issues = HandleTable("i", width=0, start=1)
    issues.register("issue-42")
    mcp_servers = HandleTable("ms", width=0, start=1)
    mcp_servers.register("server-id")
    mcp_tools = HandleTable("mt", width=0, start=1)
    mcp_tools.register("search_tool")
    resources = ResourceRegistry()
    resources.encode_text("resource://AbCdEfGhIjKlMnOpQrStUv")
    return ModelContextStreamDecoder(
        sources=sources,
        resources=resources,
        issues=issues,
        mcp_servers=mcp_servers,
        mcp_tools=mcp_tools,
    )


def test_composed_stream_decoder_applies_registry_stages_in_order_at_every_split():
    text = (
        '![file](res://0001) <ref id="chunk://1"/> kb://1 '
        "i1 ms1 mt1 res://9999"
    )
    expected = (
        "![file](resource://AbCdEfGhIjKlMnOpQrStUv) "
        '<kb doc="Doc" chunk_id="chunk-a" /> weknora://kb/kb-durable '
        "issue-42 server-id search_tool "
    )

    for split in range(len(text) + 1):
        decoder = _make_decoder()
        actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
        assert actual == expected, f"split at {split}"


def test_composed_stream_decoder_flushes_each_stage_through_later_decoders():
    decoder = _make_decoder()

    actual = decoder.feed("start <ref id=\"chunk://1\"") + decoder.flush()

    assert actual == "start "


def test_source_handle_after_simple_lowercase_unicode_boundary_is_emitted_immediately():
    sources = SourceRegistry()
    sources.register_chunk(ChunkReference(chunk_id="chunk-a", document_title="Doc"))
    decoder = SourceTextStreamDecoder(sources)

    emitted = decoder.feed("\u0130chunk://1")

    assert emitted.startswith("\u0130<kb doc=\"Doc\"")
    assert decoder.flush() == ""
