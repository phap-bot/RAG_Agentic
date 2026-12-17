from dataclasses import replace

import pytest

from rag_agentic.application.knowledge_chunking import (
    KnowledgeChunk,
    KnowledgeChunkPlan,
    KnowledgeParentChunk,
    build_knowledge_index_content,
    build_knowledge_index_rows,
    materialize_knowledge_chunks,
    prepare_knowledge_chunks,
)
from rag_agentic.chunking import STRATEGY_LEGACY, default_config
from rag_agentic.source_locations import SourceBlock


def _config(size: int = 40):
    return replace(
        default_config(),
        chunk_size=size,
        chunk_overlap=4,
        strategy=STRATEGY_LEGACY,
    )


def test_flat_knowledge_chunks_normalize_offsets_and_attach_source_locators():
    markdown = "# Policy\r\n\r\n" + "Verified source text. " * 12
    locator = {"type": "pdf", "page": 7}
    plan = prepare_knowledge_chunks(
        markdown,
        _config(),
        source_blocks=[SourceBlock(0, len(markdown), locator)],
    )

    assert plan.content == markdown.replace("\r\n", "\n")
    assert plan.parents == ()
    assert len(plan.chunks) > 1
    for sequence, chunk in enumerate(plan.chunks):
        assert chunk.seq == sequence
        assert plan.content[chunk.start : chunk.end] == chunk.content
        assert chunk.source_locators[0]["page"] == 7
        assert chunk.embedding_content().endswith(chunk.content.strip())


def test_parent_child_plan_maps_parent_indexes_and_citations():
    markdown = "# Policy\n\n" + "Verified source text supports safe handling.\n\n" * 12
    plan = prepare_knowledge_chunks(
        markdown,
        _config(100),
        source_blocks=[SourceBlock(0, len(markdown), {"type": "pdf", "page": 3})],
        parent_child=True,
        parent_size=120,
        child_size=40,
    )

    assert plan.parents
    assert len(plan.chunks) > len(plan.parents)
    assert all(parent.source_locators[0]["page"] == 3 for parent in plan.parents)
    assert all(chunk.source_locators[0]["page"] == 3 for chunk in plan.chunks)
    assert all(
        chunk.parent_index == -1 or chunk.parent_index < len(plan.parents)
        for chunk in plan.chunks
    )
    assert any(chunk.parent_index >= 0 for chunk in plan.chunks)


def test_plan_without_verified_source_blocks_has_no_invented_locators():
    plan = prepare_knowledge_chunks("Ordinary content.", _config())

    assert len(plan.chunks) == 1
    assert plan.chunks[0].source_locators == ()


def test_empty_parent_child_plan_is_safe():
    plan = prepare_knowledge_chunks("", _config(), parent_child=True)

    assert plan.content == ""
    assert plan.chunks == ()
    assert plan.parents == ()


def test_index_content_adds_only_normalized_title_and_chunk_context():
    chunk = prepare_knowledge_chunks("  body text  ", _config()).chunks[0]
    assert build_knowledge_index_content("  Safety Guide  ", chunk) == (
        "Safety Guide\nbody text"
    )
    assert build_knowledge_index_content(" \t ", chunk) == "body text"


def test_index_content_keeps_context_header_below_title():
    chunk = KnowledgeChunk("Details", "# Safety", 0, 0, 7)
    assert build_knowledge_index_content("Manual", chunk).startswith(
        "Manual\n# Safety\n\n"
    )


def test_flat_rows_link_only_persisted_text_chunks_and_create_index_rows():
    plan = KnowledgeChunkPlan(
        "alpha\n\n   \n\nbeta",
        (
            KnowledgeChunk("alpha", "Section", 0, 0, 5),
            KnowledgeChunk("  \n", "", 1, 5, 8),
            KnowledgeChunk("beta", "", 2, 8, 12),
        ),
    )
    ids = iter(("chunk-a", "chunk-b"))
    rows = materialize_knowledge_chunks(
        plan,
        tenant_id=9,
        knowledge_id="doc-1",
        knowledge_base_id="kb-1",
        id_factory=lambda: next(ids),
    )

    assert [row.id for row in rows] == ["chunk-a", "chunk-b"]
    assert (rows[0].pre_chunk_id, rows[0].next_chunk_id) == ("", "chunk-b")
    assert (rows[1].pre_chunk_id, rows[1].next_chunk_id) == ("chunk-a", "")
    assert [row["source_id"] for row in build_knowledge_index_rows(rows, "Guide")] == [
        "chunk-a",
        "chunk-b",
    ]
    assert build_knowledge_index_rows(rows, "Guide")[0]["content"] == (
        "Guide\nSection\n\nalpha"
    )


def test_parent_child_rows_link_parents_and_index_children_only():
    plan = KnowledgeChunkPlan(
        "parent body child second parent",
        (KnowledgeChunk("child", "", 0, 0, 5, 0),),
        (
            # Parent locators are retained, but parent text is not indexed.
            KnowledgeParentChunk("parent body", 0, 0, 12),
            KnowledgeParentChunk("second parent", 1, 12, 25),
        ),
    )
    ids = iter(("parent-a", "parent-b", "child-a"))
    rows = materialize_knowledge_chunks(
        plan,
        tenant_id=9,
        knowledge_id="doc-1",
        knowledge_base_id="kb-1",
        id_factory=lambda: next(ids),
    )

    assert [row.chunk_type for row in rows] == ["parent_text", "parent_text", "text"]
    assert (rows[0].pre_chunk_id, rows[0].next_chunk_id) == ("", "parent-b")
    assert (rows[1].pre_chunk_id, rows[1].next_chunk_id) == ("parent-a", "")
    assert rows[2].parent_chunk_id == "parent-a"
    assert rows[2].pre_chunk_id == rows[2].next_chunk_id == ""
    index_rows = build_knowledge_index_rows(rows, "Guide")
    assert [row["source_id"] for row in index_rows] == ["child-a"]


def test_materialization_rejects_duplicate_ids_and_invalid_parent_references():
    plan = KnowledgeChunkPlan(
        "body",
        (KnowledgeChunk("child", "", 0, 0, 5, 0),),
        (KnowledgeParentChunk("parent", 0, 0, 6),),
    )
    with pytest.raises(ValueError, match="duplicate ID"):
        materialize_knowledge_chunks(
            plan,
            tenant_id=9,
            knowledge_id="doc-1",
            knowledge_base_id="kb-1",
            id_factory=lambda: "same-id",
        )

    bad_plan = replace(
        plan,
        chunks=(KnowledgeChunk("orphan", "", 0, 0, 6, 3),),
    )
    ids = iter(("parent-a", "child-a"))
    with pytest.raises(ValueError, match="invalid parent index"):
        materialize_knowledge_chunks(
            bad_plan,
            tenant_id=9,
            knowledge_id="doc-1",
            knowledge_base_id="kb-1",
            id_factory=lambda: next(ids),
        )
