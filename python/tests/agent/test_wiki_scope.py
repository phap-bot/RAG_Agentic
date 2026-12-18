import pytest

from rag_agentic.agent.wiki_scope import (
    WikiScope,
    page_passes_wiki_scope,
    source_knowledge_ids,
)


def test_source_knowledge_ids_parse_first_delimiter_and_drop_empty_refs():
    assert source_knowledge_ids(
        {
            "source_refs": [
                " doc-1 | First title | with delimiter ",
                "doc-2",
                "|missing-id",
                "   ",
                None,
            ]
        }
    ) == ("doc-1", "doc-2")


def test_unrestricted_scope_keeps_index_pages_and_skips_provenance_lookup():
    def unexpected_lookup(_ids):
        raise AssertionError("unrestricted scope must not request tags")

    assert page_passes_wiki_scope(
        {"page_type": "index"}, WikiScope("kb-1"), unexpected_lookup
    )


def test_document_scope_requires_non_structural_page_provenance():
    scope = WikiScope("kb-1", knowledge_ids=("doc-allowed",))

    assert not page_passes_wiki_scope(
        {"page_type": "index", "source_refs": ["doc-allowed|title"]}, scope
    )
    assert not page_passes_wiki_scope({"source_refs": []}, scope)
    assert not page_passes_wiki_scope({"source_refs": ["doc-other|title"]}, scope)
    assert page_passes_wiki_scope(
        {"source_refs": ["doc-other|title", "doc-allowed|title"]}, scope
    )


def test_tag_scope_batches_unique_source_ids_and_fails_closed_without_lookup():
    page = {"source_refs": ["doc-a|A", "doc-a|duplicate", "doc-b|B"]}
    scope = WikiScope("kb-1", tag_ids=("tag-b",))
    calls = []

    def get_tags(ids):
        calls.append(tuple(ids))
        return {"doc-a": [{"id": "tag-a"}], "doc-b": [{"id": "tag-b"}]}

    assert page_passes_wiki_scope(page, scope, get_tags)
    assert calls == [("doc-a", "doc-b")]
    assert not page_passes_wiki_scope(page, scope)


def test_tag_lookup_failures_propagate_instead_of_widening_scope():
    def fail(_ids):
        raise RuntimeError("tag database unavailable")

    with pytest.raises(RuntimeError, match="tag database unavailable"):
        page_passes_wiki_scope(
            {"source_refs": ["doc-a|A"]},
            WikiScope("kb-1", tag_ids=("tag-a",)),
            fail,
        )
