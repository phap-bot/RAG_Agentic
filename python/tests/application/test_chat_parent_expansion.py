import json

from rag_agentic.application.chat_parent_expansion import (
    ChatParentChunkExpander,
    join_chunk_content,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource


class ChunkStore:
    def __init__(self, chunks=(), *, fail_ids=False, fail_children=False):
        self.chunks = {chunk.id: chunk for chunk in chunks}
        self.fail_ids = fail_ids
        self.fail_children = fail_children
        self.calls = []

    def fetch_chunks_by_ids(self, tenant_id, ids):
        self.calls.append(("ids", tenant_id, tuple(ids)))
        if self.fail_ids:
            raise RuntimeError("chunk lookup failed")
        return [self.chunks[item] for item in ids if item in self.chunks]

    def fetch_chunks_by_parent_ids(self, tenant_id, parent_ids):
        self.calls.append(("children", tenant_id, tuple(parent_ids)))
        if self.fail_children:
            raise RuntimeError("child lookup failed")
        return [chunk for chunk in self.chunks.values() if chunk.parent_chunk_id in parent_ids]


def chunk(identifier, content, **kwargs):
    return ChunkRecord(identifier, "doc", content, **kwargs)


def hit(identifier, content, *, chunk_type="text", parent_chunk_id="", image_info_json=""):
    return SearchHit(
        identifier,
        PassageSource(content, chunk_type=chunk_type, image_info_json=image_info_json),
        0.7,
        knowledge_id="doc",
        knowledge_base_id="kb",
        chunk_type=chunk_type,
        parent_chunk_id=parent_chunk_id,
        image_info_json=image_info_json,
        chunk_index=8,
    )


def test_text_hit_expands_current_content_and_only_child_scoped_images():
    first_info = json.dumps([{"url": "https://img/one", "ocr_text": "one"}])
    second_info = json.dumps([{"url": "https://img/two", "caption": "two"}])
    store = ChunkStore(
        [
            chunk(
                "parent",
                "Parent intro\n![one](https://img/one)\n![two](https://img/two)\nParent end",
                chunk_type="parent_text",
            ),
            chunk("one", "Child edited\n![one](https://img/one)", parent_chunk_id="parent"),
            chunk("two", "Sibling\n![two](https://img/two)", parent_chunk_id="parent"),
            chunk("image-one", "one", parent_chunk_id="one", chunk_type="image_ocr", image_info_json=first_info),
            chunk("image-two", "two", parent_chunk_id="two", chunk_type="image_caption", image_info_json=second_info),
        ]
    )
    result = hit("one", "Child edited\n![one](https://img/one)", parent_chunk_id="parent")

    expanded = ChatParentChunkExpander(store).expand(17, [result])[0]

    assert expanded.passage.content == (
        "Parent intro\n![one](https://img/one)\n\nParent end\n\n"
        "Child edited\n![one](https://img/one)"
    )
    assert json.loads(expanded.image_info_json) == [
        {"url": "https://img/one", "ocr_text": "one"}
    ]
    assert expanded.content_rewritten
    assert expanded.sub_chunk_ids == ("one",)
    assert expanded.chunk_index == 8
    assert store.calls[0] == ("ids", 17, ("parent",))


def test_image_hit_keeps_grandparent_text_and_reattaches_ocr_once():
    info = json.dumps([{"url": "https://img/page", "ocr_text": "Recognized page body"}])
    store = ChunkStore(
        [
            chunk("grand", "Document introduction\n![page](https://img/page)", chunk_type="parent_text"),
            chunk("text", "![page](https://img/page)", chunk_type="text", parent_chunk_id="grand", chunk_index=3),
            chunk("ocr", "Recognized page body", chunk_type="image_ocr", parent_chunk_id="text", image_info_json=info),
        ]
    )
    result = hit("ocr", "Recognized page body", chunk_type="image_ocr", parent_chunk_id="text", image_info_json=info)

    expanded = ChatParentChunkExpander(store).expand(4, [result])[0]

    assert expanded.passage.content.count("Recognized page body") == 1
    assert expanded.passage.content.startswith("Document introduction")
    assert expanded.passage.content.count("![page](https://img/page)") == 1
    assert json.loads(expanded.image_info_json) == [{"url": "https://img/page", "ocr_text": ""}]
    assert expanded.chunk_index == 3
    assert expanded.sub_chunk_ids == ("ocr",)
    assert expanded.content_rewritten


def test_parent_lookup_failure_fails_open_but_captures_image_vector_evidence():
    result = hit(
        "vector",
        "caption",
        chunk_type="image_vector",
        parent_chunk_id="missing-parent",
        image_info_json='[{"url":"resource://page-image"}]',
    )

    expanded = ChatParentChunkExpander(ChunkStore(fail_ids=True)).expand(9, [result])[0]

    assert expanded.passage.content == "caption"
    assert expanded.content_rewritten is False
    assert expanded.matched_images == (
        {"chunk_id": "vector", "knowledge_base_id": "kb", "url": "resource://page-image"},
    )


def test_child_lookup_failure_still_expands_context_without_unscoped_images():
    store = ChunkStore(
        [
            chunk("parent", "Parent context\n![hidden](https://img/hidden)", chunk_type="parent_text"),
            chunk("child", "Current child", parent_chunk_id="parent"),
        ],
        fail_children=True,
    )

    expanded = ChatParentChunkExpander(store).expand(
        2, [hit("child", "Current child", parent_chunk_id="parent")]
    )[0]

    assert expanded.passage.content == "Parent context\n\nCurrent child"
    assert expanded.image_info_json == ""
    assert expanded.content_rewritten


def test_malformed_image_info_array_drops_all_entries_like_go_unmarshal():
    store = ChunkStore(
        [
            chunk(
                "parent",
                "Parent context\n![image](https://img/image)",
                chunk_type="parent_text",
            ),
            chunk("child", "Current child", parent_chunk_id="parent"),
            chunk(
                "image-child",
                "caption",
                parent_chunk_id="child",
                chunk_type="image_caption",
                image_info_json='[{"url":"https://img/image","caption":"caption"},42]',
            ),
        ]
    )

    expanded = ChatParentChunkExpander(store).expand(
        2, [hit("child", "Current child", parent_chunk_id="parent")]
    )[0]

    assert expanded.image_info_json == ""
    assert "![image](https://img/image)" not in expanded.passage.content


def test_join_chunk_content_uses_codepoint_overlap_and_safe_fallback():
    overlap = "界" * 12

    assert join_chunk_content("前文" + overlap, overlap + "后文", "\n\n") == "前文" + overlap + "后文"
    assert join_chunk_content("short", "short", "\n\n") == "short"
    assert join_chunk_content("short", "short suffix", "\n\n") == "short\n\nshort suffix"
    assert join_chunk_content(
        "这是完整当前文本并且包含足够长的重叠片段",
        "完整当前文本并且包含足够长的重叠",
        "\n",
    ) == "这是完整当前文本并且包含足够长的重叠片段"
