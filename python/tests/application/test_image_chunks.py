from datetime import datetime, timezone
import json

from rag_agentic.application.image_chunks import ImageChunkContext, build_image_child_chunks


def test_builds_ocr_and_caption_children_with_shared_image_metadata():
    now = datetime(2026, 1, 2, tzinfo=timezone.utc)
    context = ImageChunkContext(
        tenant_id=7,
        knowledge_id="knowledge",
        knowledge_base_id="kb",
        parent_chunk_id="parent",
        source_locators=[{"type": "pdf", "page": 3}],
    )
    image_info = {"sha256": "abc", "url": "provider://image", "caption": "A chart", "ocr_text": "Q1"}

    chunks = build_image_child_chunks(
        context,
        image_info,
        caption="A chart",
        ocr_text="Q1",
        now=now,
        id_factory=iter(["ocr-id", "caption-id"]).__next__,
    )

    assert [chunk["chunk_type"] for chunk in chunks] == ["image_ocr", "image_caption"]
    assert [chunk["content"] for chunk in chunks] == ["Q1", "A chart"]
    assert [chunk["id"] for chunk in chunks] == ["ocr-id", "caption-id"]
    for chunk in chunks:
        assert chunk["tenant_id"] == 7
        assert chunk["knowledge_id"] == "knowledge"
        assert chunk["knowledge_base_id"] == "kb"
        assert chunk["parent_chunk_id"] == "parent"
        assert chunk["source_locators"] == [{"type": "pdf", "page": 3}]
        assert chunk["is_enabled"] is True
        assert chunk["flags"] == 1
        assert chunk["image_info"] == json.dumps([image_info], separators=(",", ":"))
        assert chunk["created_at"] is now
        assert chunk["updated_at"] is now


def test_omits_empty_outputs_and_preserves_whitespace_content():
    context = ImageChunkContext(tenant_id=1, knowledge_id="k", knowledge_base_id="b", parent_chunk_id="p")

    chunks = build_image_child_chunks(context, {"url": "u"}, caption=" ", ocr_text="")

    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "image_caption"
    assert chunks[0]["content"] == " "
