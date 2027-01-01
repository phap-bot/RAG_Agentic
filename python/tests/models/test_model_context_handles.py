from concurrent.futures import ThreadPoolExecutor
import json
import unittest

from rag_agentic.models.api import FunctionCall, LLMToolCall, Message, ToolCall
from rag_agentic.models.model_context import (
    BidirectionalHandleTable,
    ChunkReference,
    HandleStreamDecoder,
    HandleTable,
    SourceRegistry,
    SourceTextStreamDecoder,
    canonical_source_handle,
)
from rag_agentic.models.tool_policy import source_argument_allowed, source_output_allowed


class ModelContextHandleTests(unittest.TestCase):
    def test_public_table_allocates_stable_padded_handles_and_isolates_namespaces(self):
        chunks = HandleTable("c", 3, 0)
        self.assertEqual("c000", chunks.register("chunk-a"))
        self.assertEqual("c000", chunks.register(" chunk-a "))
        self.assertEqual("c001", chunks.register("chunk-b"))
        self.assertEqual(("chunk-b", True), chunks.resolve(" c001 "))
        self.assertEqual(("", False), chunks.resolve("ref-1"))
        self.assertEqual(("c000", True), chunks.handle("chunk-a"))
        self.assertEqual(2, len(chunks))
        self.assertFalse(chunks.empty())

        refs = HandleTable("ref-", 0, 1)
        self.assertEqual("ref-1", refs.register("chunk-a"))
        self.assertEqual(("chunk-a", True), refs.resolve("ref-1"))

    def test_generic_table_keeps_dedup_key_separate_from_decoded_value_and_merges_metadata(self):
        table = BidirectionalHandleTable[list[str]]("doc://", 0, 1)
        handle = table.register("canonical-key", "durable/document-id", ["first"])
        repeated = table.register(
            "canonical-key",
            "ignored-value",
            ["second"],
            lambda existing, added: existing + added,
        )
        self.assertEqual("doc://1", handle)
        self.assertEqual(handle, repeated)
        self.assertEqual(("durable/document-id", ["first", "second"], True), table.resolve(handle))
        self.assertEqual((handle, True), table.handle_for_key("canonical-key"))
        self.assertEqual(1, table.size())

    def test_known_text_replaces_longest_values_and_only_decodes_word_bounded_handles(self):
        table = HandleTable("i", 0, 1)
        short = table.register("summary/abc")
        long = table.register("prefix/summary/abc/suffix")
        self.assertEqual("i2 i1", table.encode_known_text("prefix/summary/abc/suffix summary/abc"))
        self.assertEqual("issue i1x xi10 (summary/abc)", table.decode_known_text("issue i1x xi10 (i1)"))
        self.assertEqual("i1", short)
        self.assertEqual("i2", long)

    def test_decode_uses_literal_replacement_for_dollar_values(self):
        table = HandleTable("i", 0, 1)
        table.register("issue-$1")
        self.assertEqual("read issue-$1", table.decode_known_text("read i1"))

    def test_concurrent_registration_returns_one_stable_handle_per_key(self):
        table = HandleTable("c", 3, 0)
        values = [f"chunk-{index}" for index in range(100)]
        with ThreadPoolExecutor(max_workers=12) as pool:
            handles = list(pool.map(table.register, values * 4))
        by_value = {value: table.handle(value)[0] for value in values}
        self.assertEqual(100, len(set(by_value.values())))
        for index, value in enumerate(values):
            self.assertEqual(by_value[value], handles[index])
            self.assertEqual(by_value[value], handles[index + 100])
            self.assertEqual((value, True), table.resolve(by_value[value]))
        self.assertEqual(100, len(table))

    def test_source_registry_reuses_chunk_handle_merges_metadata_and_tracks_evidence(self):
        registry = SourceRegistry()
        context_handle = registry.register_context_chunk(
            ChunkReference(chunk_id="chunk-a", document_title="Guide")
        )
        self.assertEqual("chunk://1", context_handle)
        self.assertFalse(registry.is_citable(context_handle))

        handle = registry.register_chunk(
            ChunkReference(
                chunk_id="chunk-a",
                knowledge_id="doc-a",
                knowledge_base_id="kb-a",
                chunk_index=7,
                chunk_type="text",
            )
        )
        self.assertEqual(context_handle, handle)
        self.assertTrue(registry.is_citable(handle))
        resolved = registry.resolve(handle)
        self.assertEqual("chunk://", resolved.prefix)
        self.assertEqual("chunk-a", resolved.durable_id)
        self.assertEqual(
            ChunkReference(
                chunk_id="chunk-a",
                knowledge_id="doc-a",
                knowledge_base_id="kb-a",
                document_title="Guide",
                chunk_index=7,
                chunk_type="text",
            ),
            resolved.chunk,
        )
        self.assertEqual(1, registry.count())

    def test_source_registry_rejects_unknown_or_cross_namespace_model_handles(self):
        registry = SourceRegistry()
        self.assertEqual("", registry.register_document("doc://99"))
        self.assertEqual("", registry.register_document("chunk://1"))
        self.assertEqual("", registry.register_chunk(ChunkReference(chunk_id="url://1")))
        self.assertEqual("doc://1", registry.register_document("doc://0"))
        self.assertEqual("doc://2", registry.register_document("doc://01"))

        chunk = registry.register_chunk(ChunkReference(chunk_id="durable-chunk"))
        self.assertEqual(chunk, registry.register_chunk(ChunkReference(chunk_id="CHUNK://1")))
        self.assertEqual(chunk, registry.register_chunk(ChunkReference(chunk_id="c1")))
        self.assertEqual("chunk://1", canonical_source_handle(" C1 "))
        self.assertEqual("", canonical_source_handle("c0"))

    def test_source_registry_allocates_independent_spaces_and_canonicalizes_web_fragments(self):
        registry = SourceRegistry()
        document = registry.register_document("document-id")
        knowledge_base = registry.register_knowledge_base("kb-id")
        first_web = registry.register_web("https://example.com/page?q=1#first", "")
        same_web = registry.register_web("https://example.com/page?q=1#second", "Page title")
        self.assertEqual("doc://1", document)
        self.assertEqual("kb://1", knowledge_base)
        self.assertEqual("url://1", first_web)
        self.assertEqual(first_web, same_web)
        self.assertFalse(registry.is_citable(document))
        self.assertTrue(registry.is_citable(first_web))
        resolved_web = registry.resolve(first_web)
        self.assertEqual("https://example.com/page?q=1#first", resolved_web.durable_id)
        self.assertEqual("Page title", registry.web_pages.resolve(first_web)[1])
        self.assertEqual(1, registry.count())

    def test_source_registry_distinguishes_navigation_registration_from_evidence(self):
        registry = SourceRegistry(citations_enabled=False)
        handle = registry.register_web("https://example.com")
        self.assertEqual("url://1", handle)
        self.assertTrue(registry.is_citable(handle))
        self.assertFalse(registry.citations_enabled)
        self.assertEqual(1, registry.count())

    def test_source_text_decode_preserves_unknown_handles_and_restores_known_values(self):
        registry = SourceRegistry()
        chunk = registry.register_chunk(
            ChunkReference(
                chunk_id="chunk-a",
                knowledge_id="doc-a",
                document_title="Guide",
            )
        )
        document = registry.register_document("doc-a")
        knowledge_base = registry.register_knowledge_base("kb-a")
        web = registry.register_web("https://example.com/page?q=1#section")
        source_text = f"{chunk}, {document}, {knowledge_base}, {web}, kb://999, url://1abc"
        self.assertEqual(
            "weknora://chunk/chunk-a, weknora://doc/doc-a, weknora://kb/kb-a, "
            "https://example.com/page?q=1#section, kb://999, url://1abc",
            registry.decode_durable_text(source_text),
        )
        self.assertEqual(
            "chunk-a, doc-a, kb-a, https://example.com/page?q=1#section, kb://999, url://1abc",
            registry.decode_bare_text(source_text),
        )
        self.assertEqual(["kb://999"], registry.unresolved_text_handles(source_text))
        self.assertEqual(["kb://999", "kb://999"], registry.unresolved_text_handles("kb://999 and kb://999"))

    def test_durable_uri_encoding_registers_addressability_without_citation_evidence(self):
        registry = SourceRegistry()
        encoded = registry.encode_durable_uris(
            "read weknora://kb/kb-a, weknora://doc/doc-a, weknora://chunk/chunk-a"
        )
        self.assertEqual("read kb://1, doc://1, chunk://1", encoded)
        self.assertFalse(registry.is_citable("chunk://1"))
        self.assertEqual(
            "read weknora://kb/kb-a, weknora://doc/doc-a, weknora://chunk/chunk-a",
            registry.decode_durable_text(encoded),
        )

    def test_compact_known_text_replaces_registered_long_values_before_substrings(self):
        registry = SourceRegistry()
        registry.register_document("same-id")
        registry.register_web("https://example.com/same-id#section")
        compacted = registry.compact_known_text(
            "Source https://example.com/same-id#section; document same-id"
        )
        self.assertEqual("Source url://1; document doc://1", compacted)

    def test_expand_handles_cites_current_evidence_and_uses_durable_fallbacks(self):
        registry = SourceRegistry()
        evidence = registry.register_chunk(
            ChunkReference(
                chunk_id="chunk-a",
                knowledge_id="doc-a",
                knowledge_base_id="kb-a",
                document_title='Guide "A" & B',
            )
        )
        navigation = registry.register_context_chunk(
            ChunkReference(chunk_id="chunk-b", knowledge_id="doc-b")
        )
        document = registry.register_document("doc-a")
        knowledge_base = registry.register_knowledge_base("kb-a")
        web = registry.register_web("https://example.com/page", "Example & Docs")
        self.assertEqual(
            'Evidence <kb doc="Guide &#34;A&#34; &amp; B" chunk_id="chunk-a" kb_id="kb-a" />',
            registry.expand_handle_text(f"Evidence {evidence}"),
        )
        self.assertEqual("weknora://doc/doc-b", registry.expand_handle_text(navigation))
        self.assertEqual("weknora://doc/doc-a", registry.expand_handle_text(document))
        self.assertEqual("weknora://kb/kb-a", registry.expand_handle_text(knowledge_base))
        self.assertEqual("https://example.com/page", registry.expand_handle_text(web))
        self.assertEqual("missing  end", registry.expand_handle_text("missing kb://99 end"))
        self.assertEqual(
            '<web url="https://example.com/page" title="Example &amp; Docs" />',
            registry.citation_tag(web),
        )

    def test_disabled_citations_expand_known_chunk_to_its_document(self):
        registry = SourceRegistry(citations_enabled=False)
        handle = registry.register_chunk(
            ChunkReference(chunk_id="chunk-a", knowledge_id="doc-a")
        )
        self.assertEqual("weknora://doc/doc-a", registry.expand_handle_text(handle))

    def test_expand_text_only_emits_canonical_registered_evidence_citations(self):
        registry = SourceRegistry()
        chunk = registry.register_chunk(
            ChunkReference(chunk_id="chunk-a", document_title="Doc", knowledge_base_id="kb-a")
        )
        web = registry.register_web("https://example.com", "Example")
        registry.register_context_chunk(ChunkReference(chunk_id="navigation-only"))
        self.assertEqual(
            '<kb doc="Doc" chunk_id="chunk-a" kb_id="kb-a" /> '
            '<web url="https://example.com" title="Example" />  ',
            registry.expand_text(
                f'<ref id="{chunk}"/> <ref id="{web}"/> '
                '<ref id="chunk://2"/> <ref id="url://999"/>'
            ),
        )
        self.assertEqual("x   y", registry.expand_text('x <kb doc="forged"/> <web url="forged"/> y'))

    def test_expand_text_preserves_literal_refs_and_drops_protocol_refs_when_disabled(self):
        registry = SourceRegistry(citations_enabled=False)
        text = 'literal <ref weknora_id="c1"/> and <ref id="example"/>; protocol <ref id="chunk://1"/>'
        self.assertEqual(
            'literal <ref weknora_id="c1"/> and <ref id="example"/>; protocol ',
            registry.expand_text(text),
        )
        self.assertEqual("legacy ", registry.expand_text('legacy <ref id="c1"/>'))

    def test_expand_text_handles_json_escaped_citation_markup(self):
        registry = SourceRegistry()
        handle = registry.register_chunk(
            ChunkReference(chunk_id="chunk-a", document_title="Guide")
        )
        encoded_json = '{"citation":"<ref id=\\"' + handle + '\\"/>"}'
        decoded = json.loads(registry.expand_text(encoded_json))
        self.assertEqual('<kb doc="Guide" chunk_id="chunk-a" />', decoded["citation"])

    def test_source_text_stream_decoder_holds_handles_across_every_chunk_boundary(self):
        registry = SourceRegistry(citations_enabled=False)
        registry.register_knowledge_base("kb-a")
        registry.register_document("doc-a")
        registry.register_web("https://example.com/page")
        registry.register_context_chunk(ChunkReference(chunk_id="chunk-a", knowledge_id="doc-a"))
        text = "undo: kb://1 then url://1; doc://1 and chunk://1, unknown kb://9"
        expected = (
            "undo: weknora://kb/kb-a then https://example.com/page; weknora://doc/doc-a "
            "and weknora://doc/doc-a, unknown "
        )
        for split in range(len(text) + 1):
            decoder = SourceTextStreamDecoder(registry)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual(expected, actual, f"split at {split}")

    def test_source_text_stream_decoder_expands_and_filters_split_citation_tags(self):
        registry = SourceRegistry()
        chunk = registry.register_chunk(
            ChunkReference(chunk_id="chunk-a", document_title="Doc")
        )
        web = registry.register_web("https://example.com", "Example")
        text = f'before <ref id="{chunk}"/> and <ref id="{web}"/> <ref id="chunk://99"/> <kb forged="yes"/>'
        expected = (
            'before <kb doc="Doc" chunk_id="chunk-a" /> and '
            '<web url="https://example.com" title="Example" />  '
        )
        for split in range(len(text) + 1):
            decoder = SourceTextStreamDecoder(registry)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual(expected, actual, f"split at {split}")

    def test_source_text_stream_decoder_preserves_split_literal_reference_tags(self):
        registry = SourceRegistry()
        text = '写法是 <ref weknora_id="c1"/>，以及 <ref id="example"/>。'

        for split in range(len(text) + 1):
            decoder = SourceTextStreamDecoder(registry)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual(text, actual, f"split at {split}")

    def test_source_text_stream_decoder_drops_html_escaped_handle_references(self):
        registry = SourceRegistry()
        registry.register_chunk(ChunkReference(chunk_id="chunk-a", document_title="Doc"))
        text = '<ref id="chunk&#58;//1"/> <ref id="chunk&#58;//99"/>'

        self.assertEqual(" ", registry.expand_text(text))
        for split in range(len(text) + 1):
            decoder = SourceTextStreamDecoder(registry)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual(" ", actual, f"split at {split}")

    def test_source_text_stream_decoder_preserves_split_literal_reference_in_fence(self):
        registry = SourceRegistry()
        registry.register_chunk(ChunkReference(chunk_id="chunk-a", document_title="Doc"))
        text = '```html\n<ref id="example"/>\n```'

        for split in range(len(text) + 1):
            decoder = SourceTextStreamDecoder(registry)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual(text, actual, f"split at {split}")

    def test_public_citations_compact_to_request_handles_without_granting_evidence(self):
        registry = SourceRegistry()
        public = (
            'Knowledge <kb doc="A &amp; B.pdf" chunk_id="chunk-real" kb_id="kb-real" />; '
            'web <web url="https://example.com/a?x=1&amp;y=2" title="Example &amp; More" />'
        )

        compacted = registry.compact_public_citations(public, evidence=False)

        self.assertEqual(
            'Knowledge <ref id="chunk://1"/>; web <ref id="url://1"/>', compacted
        )
        self.assertEqual(" ", registry.expand_text('<ref id="chunk://1"/> <ref id="url://1"/>'))
        registry.register_chunk(ChunkReference(chunk_id="chunk-real"))
        registry.register_web("https://example.com/a?x=1&y=2")
        self.assertEqual(
            '<kb doc="A &amp; B.pdf" chunk_id="chunk-real" kb_id="kb-real" /> '
            '<web url="https://example.com/a?x=1&amp;y=2" title="Example &amp; More" />',
            registry.expand_text('<ref id="chunk://1"/> <ref id="url://1"/>'),
        )

    def test_public_citation_compaction_preserves_json_string_escaping(self):
        registry = SourceRegistry()
        registry.register_chunk(ChunkReference(chunk_id="chunk-real"))
        input_json = r'{"citation":"<kb doc=\"Guide\" chunk_id=\"chunk-real\" />"}'

        encoded = registry.compact_public_citations(input_json, evidence=False)
        decoded = json.loads(encoded)

        self.assertEqual('<ref id="chunk://1"/>', decoded["citation"])

    def test_source_message_encoding_replays_history_without_mutating_callers(self):
        registry = SourceRegistry()
        messages = [
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        function=FunctionCall(
                            name="knowledge_search",
                            arguments=(
                                '{"knowledge_base_ids":["kb-real"],'
                                '"knowledge_ids":["doc-real"]}'
                            ),
                        )
                    )
                ],
            ),
            Message(
                role="tool",
                name="knowledge_search",
                content=(
                    '<chunk chunk_id="chunk-real" knowledge_id="doc-real" '
                    'knowledge_base_id="kb-real" knowledge_title="Legacy Doc">content</chunk>'
                ),
            ),
            Message(
                role="assistant",
                content='Legacy answer <kb doc="Legacy Doc" chunk_id="chunk-real" kb_id="kb-real" />',
            ),
        ]

        encoded = registry.encode_messages_with_policies(
            messages, source_argument_allowed, source_output_allowed
        )

        self.assertEqual(
            {"knowledge_base_ids": ["kb://1"], "knowledge_ids": ["doc-real"]},
            json.loads(encoded[0].tool_calls[0].function.arguments),
        )
        self.assertIn('chunk_id="chunk://1"', encoded[1].content)
        self.assertIn('knowledge_id="doc://1"', encoded[1].content)
        self.assertEqual('Legacy answer <ref id="chunk://1"/>', encoded[2].content)
        self.assertEqual(
            messages[0].tool_calls[0].function.arguments,
            '{"knowledge_base_ids":["kb-real"],"knowledge_ids":["doc-real"]}',
        )
        self.assertEqual("", registry.expand_text('<ref id="chunk://1"/>'))

    def test_source_message_encoding_gates_dynamic_tool_results_and_restores_web_targets(self):
        registry = SourceRegistry()
        registry.register_web("https://example.com/one?a=1&b=2", "First")
        messages = [
            Message(role="tool", name="call_mcp_tool", content='{"knowledge_id":"doc-real"}'),
            Message(
                role="tool",
                name="web_search",
                content='<retrieval><page id="url://1" title="First"></page></retrieval>',
            ),
        ]

        encoded = registry.encode_messages_with_policies(
            messages, source_argument_allowed, source_output_allowed
        )

        self.assertEqual('{"knowledge_id":"doc-real"}', encoded[0].content)
        self.assertIn('url="https://example.com/one?a=1&amp;b=2"', encoded[1].content)
        replayed = registry.encode_messages_with_policies(
            encoded, source_argument_allowed, source_output_allowed
        )
        self.assertEqual(encoded[1].content, replayed[1].content)

    def test_source_text_stream_flush_preserves_partial_ordinary_scheme_prefix(self):
        registry = SourceRegistry(citations_enabled=False)
        decoder = SourceTextStreamDecoder(registry)
        self.assertEqual("see kb:/", decoder.feed("see kb:/") + decoder.flush())

    def test_handle_stream_decoder_restores_split_handles_at_every_boundary(self):
        table = HandleTable("ms", width=0, start=1)
        handle = table.register("my-server-id")
        text = f"route {handle} now"

        for split in range(len(text) + 1):
            decoder = HandleStreamDecoder(table)
            actual = decoder.feed(text[:split]) + decoder.feed(text[split:]) + decoder.flush()
            self.assertEqual("route my-server-id now", actual, f"split at {split}")

    def test_handle_stream_decoder_preserves_unknown_and_non_numeric_handles(self):
        table = HandleTable("i", width=0, start=1)
        table.register("issue-id")
        decoder = HandleStreamDecoder(table)

        actual = decoder.feed("known i1 unknown i99 invalid iabc") + decoder.flush()

        self.assertEqual("known issue-id unknown i99 invalid iabc", actual)

    def test_tool_argument_codec_obeys_source_key_and_bare_text_policies(self):
        registry = SourceRegistry(citations_enabled=False)
        registry.register_knowledge_base("kb-durable")
        registry.register_document("doc-durable")
        call = LLMToolCall(
            function=FunctionCall(
                name="database_query",
                arguments=json.dumps(
                    {
                        "knowledge_base_ids": ["kb://1", "kb://99"],
                        "sql": "select 'doc://1', 'url://1'",
                        "opaque": {"knowledge_id": "doc://1", "text": "url://1"},
                    }
                ),
            )
        )

        registry.decode_tool_calls_with_policy(
            [call],
            lambda tool, key: tool == "database_query" and key == "knowledge_base_ids",
            lambda tool, key: tool == "database_query" and key == "sql",
        )
        decoded = json.loads(call.function.arguments)

        self.assertEqual(["kb-durable", "kb://99"], decoded["knowledge_base_ids"])
        self.assertEqual("select 'doc-durable', 'url://1'", decoded["sql"])
        self.assertEqual("weknora://doc/doc-durable", decoded["opaque"]["knowledge_id"])
        self.assertEqual("url://1", decoded["opaque"]["text"])

    def test_tool_argument_encoder_compacts_only_known_ids_and_durable_uris(self):
        registry = SourceRegistry(citations_enabled=False)
        registry.register_knowledge_base("kb-durable")
        call = LLMToolCall(
            function=FunctionCall(
                name="dynamic_tool",
                arguments=(
                    '{"knowledge_base_ids":["kb-durable"],'
                    '"untrusted":"kb-durable",'
                    '"durable":"weknora://kb/kb-from-uri"}'
                ),
            )
        )

        registry.encode_tool_calls_with_policy(
            [call],
            lambda tool, key: tool == "dynamic_tool" and key == "knowledge_base_ids",
        )
        encoded = json.loads(call.function.arguments)

        self.assertEqual(["kb://1"], encoded["knowledge_base_ids"])
        self.assertEqual("kb-durable", encoded["untrusted"])
        self.assertEqual("kb://2", encoded["durable"])

    def test_tool_argument_registration_uses_declared_source_key_spaces(self):
        registry = SourceRegistry(citations_enabled=False)
        registry.register_tool_arguments(
            json.dumps(
                {
                    "knowledge_base_id": "weknora://kb/kb-durable",
                    "source_refs": ["doc-durable| A title | kept"],
                    "chunk_id": "chunk-durable",
                    "url": "https://example.com/page#section",
                    "ignored": {"knowledge_id": "must-not-register"},
                }
            ),
            lambda key: key in {"knowledge_base_id", "source_refs", "chunk_id", "url"},
            evidence=True,
        )

        self.assertEqual(("kb://1", True), registry.knowledge_bases.handle_for_key("kb-durable"))
        self.assertEqual(("doc://1", True), registry.documents.handle_for_key("doc-durable"))
        self.assertEqual(("chunk://1", True), registry.chunks.handle_for_key("chunk-durable"))
        self.assertEqual(("url://1", True), registry.web_pages.handle_for_key("https://example.com/page"))
        self.assertEqual(("", False), registry.documents.handle_for_key("must-not-register"))
        self.assertTrue(registry.is_citable("chunk://1"))

    def test_tool_argument_registration_ignores_malformed_json(self):
        registry = SourceRegistry(citations_enabled=False)

        registry.register_tool_arguments(
            '{"knowledge_id":"doc-durable"', lambda _key: True
        )

        self.assertEqual(0, registry.documents.size())

    def test_unresolved_tool_handles_include_scheme_and_legacy_id_fields(self):
        registry = SourceRegistry(citations_enabled=False)
        registry.register_knowledge_base("kb-durable")
        raw = json.dumps(
            {
                "knowledge_base_ids": ["kb://1", "kb://99"],
                "knowledge_id": "d9",
                "opaque": "chunk://88",
                "plain_text": "d10",
            }
        )

        unresolved = registry.unresolved_tool_handles_with_policy(
            "read_document",
            raw,
            lambda _tool, key: key in {"knowledge_base_ids", "knowledge_id"},
        )

        self.assertEqual(["chunk://88", "doc://9", "kb://99"], unresolved)


if __name__ == "__main__":
    unittest.main()
