from rag_agentic.application.chat_citation_sources import ChatCitationSourceExpander
from rag_agentic.application.chat_references import ChatReference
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
            raise RuntimeError("sibling lookup failed")
        return [
            chunk for chunk in self.chunks.values() if chunk.parent_chunk_id in parent_ids
        ]


def record(identifier, content, **kwargs):
    return ChunkRecord(
        identifier, "doc", content, **({"knowledge_base_id": "kb"} | kwargs)
    )


def rewritten(identifier="anchor", content="anchor body", **kwargs):
    return ChatReference(
        id=identifier,
        content=content,
        knowledge_id="doc",
        knowledge_base_id="kb",
        content_rewritten=True,
        content_revision=kwargs.pop("content_revision", 1),
        **kwargs,
    )


def test_expansion_uses_verified_same_document_siblings_and_stable_order():
    store = ChunkStore(
        [
            record("anchor", "First passage", parent_chunk_id="parent", chunk_index=2, content_revision=1),
            record("earlier", "Earlier passage", parent_chunk_id="parent", chunk_index=1),
            record("unrelated", "Not in expanded context", parent_chunk_id="parent", chunk_index=0),
            record("foreign", "Earlier passage", knowledge_base_id="other-kb", parent_chunk_id="parent"),
            record("disabled", "Earlier passage", parent_chunk_id="parent", enabled=False),
            record("parent", "container", chunk_type="parent_text"),
        ]
    )
    result = rewritten(content="Earlier passage\n\nFirst passage")

    attached = ChatCitationSourceExpander(store).attach(7, [result])[0]

    assert [source.id for source in attached.citation_sources] == ["earlier", "anchor"]
    assert [source.content for source in attached.citation_sources] == [
        "Earlier passage",
        "First passage",
    ]
    assert all(not source.content_rewritten for source in attached.citation_sources)
    assert store.calls[0] == ("ids", 7, ("anchor",))


def test_changed_anchor_revision_drops_expanded_citation_evidence():
    store = ChunkStore(
        [record("anchor", "replacement", parent_chunk_id="parent", content_revision=2)]
    )

    attached = ChatCitationSourceExpander(store).attach(
        7, [rewritten(content="stale context", content_revision=1)]
    )[0]

    assert attached.citation_sources == ()


def test_anchor_lookup_failure_leaves_rewritten_hit_without_citations():
    result = ChatReference(
        id="anchor",
        content="merged body",
        knowledge_id="doc",
        knowledge_base_id="kb",
        sub_chunk_ids=("sub",),
    )

    attached = ChatCitationSourceExpander(ChunkStore(fail_ids=True)).attach(7, [result])[0]

    assert attached.citation_sources == ()
    assert attached.content_rewritten


def test_sibling_lookup_failure_keeps_the_verified_anchor_source():
    image_ref = "resource://AbCdEfGhIjKlMnOpQrStUv"
    anchor = record("anchor", "Text passage", parent_chunk_id="parent", content_revision=1)
    image = record(
        "image-child",
        "OCR body",
        parent_chunk_id="anchor",
        chunk_type="image_ocr",
        image_info_json='[{"url":"' + image_ref + '"}]',
    )
    store = ChunkStore([anchor, image], fail_children=True)

    attached = ChatCitationSourceExpander(store).attach(7, [rewritten()])[0]

    assert [source.id for source in attached.citation_sources] == ["anchor"]
    assert attached.evidence_handles == ()


def test_chat_reference_adapter_preserves_merge_and_revision_fields():
    source = SearchHit(
        "anchor",
        PassageSource("body"),
        0.8,
        knowledge_id="doc",
        knowledge_base_id="kb",
        content_revision=3,
        content_rewritten=True,
        sub_chunk_ids=("child",),
    )

    reference = ChatReference.from_search_hit(source)

    assert reference.content_revision == 3
    assert reference.content_rewritten
    assert reference.sub_chunk_ids == ("child",)


def test_subchunk_image_resource_is_recorded_for_message_file_authorization():
    image_ref = "resource://AbCdEfGhIjKlMnOpQrStUv"
    anchor = record("anchor", "Text passage", parent_chunk_id="document", content_revision=1)
    image = record(
        "image-child",
        "OCR body",
        parent_chunk_id="anchor",
        chunk_type="image_ocr",
        image_info_json='[{"url":"' + image_ref + '"}]',
    )
    store = ChunkStore([anchor, image])

    attached = ChatCitationSourceExpander(store).attach(
        7, [rewritten(content="Text passage", sub_chunk_ids=("image-child",))]
    )[0]

    assert [source.id for source in attached.citation_sources] == ["anchor", "image-child"]
    assert attached.evidence_handles == (image_ref,)


def test_malformed_image_info_does_not_create_citation_or_evidence_handle():
    image_ref = "resource://AbCdEfGhIjKlMnOpQrStUv"
    anchor = record("anchor", "Text passage", parent_chunk_id="document", content_revision=1)
    image = record(
        "image-child",
        "OCR body",
        parent_chunk_id="anchor",
        chunk_type="image_ocr",
        image_info_json='[{"url":"' + image_ref + '"},42]',
    )

    attached = ChatCitationSourceExpander(ChunkStore([anchor, image])).attach(
        7, [rewritten(content="Text passage")]
    )[0]

    assert [source.id for source in attached.citation_sources] == ["anchor"]
    assert attached.evidence_handles == ()


def test_subchunk_identity_is_included_even_when_context_does_not_contain_full_body():
    anchor = record("anchor", "context", content_revision=1)
    subchunk = record("sub", "exact passage", chunk_index=2)
    result = rewritten(content="partial", sub_chunk_ids=("sub",))

    attached = ChatCitationSourceExpander(ChunkStore([anchor, subchunk])).attach(7, [result])[0]

    assert [source.id for source in attached.citation_sources] == ["anchor", "sub"]

