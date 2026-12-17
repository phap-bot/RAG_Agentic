from dataclasses import replace

from rag_agentic.application.knowledge_chunking import (
    KnowledgeChunk,
    build_knowledge_index_content,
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
