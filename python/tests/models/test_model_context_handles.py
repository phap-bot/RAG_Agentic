from concurrent.futures import ThreadPoolExecutor
import unittest

from rag_agentic.models.model_context import BidirectionalHandleTable, HandleTable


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


if __name__ == "__main__":
    unittest.main()
