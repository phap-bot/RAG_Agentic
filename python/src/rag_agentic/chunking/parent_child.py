"""Two-level chunk mapping for retrieval-sized children and context parents."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from rag_agentic.chunking.strategy import (
    Diagnostics,
    SplitterConfig,
    ensure_defaults,
    merge_breadcrumbs,
)
from rag_agentic.chunking.token_budget import (
    Chunk,
    enforce_chunk_budget,
    token_rune_budget,
)


@dataclass(frozen=True)
class ChildChunk(Chunk):
    parent_index: int = -1


@dataclass(frozen=True)
class ParentChildResult:
    parents: tuple[Chunk, ...] = ()
    children: tuple[ChildChunk, ...] = ()


def map_children_to_source(parent: Chunk, children: list[Chunk]) -> list[Chunk]:
    """Translate local child offsets, excluding synthetic parent prefixes."""
    offset = parent.end - len(parent.content)
    mapped: list[Chunk] = []
    for child in children:
        start = max(parent.start, offset + child.start)
        end = offset + child.end
        if end <= start:
            continue
        mapped.append(
            Chunk(
                child.content,
                child.context_header,
                child.seq,
                start,
                end,
            )
        )
    return mapped


def split_text_parent_child(
    text: str, parent_config: SplitterConfig, child_config: SplitterConfig
) -> ParentChildResult:
    """Legacy two-level splitter retained for Go-compatible comparisons."""
    from rag_agentic.chunking.legacy_splitter import split_text

    parents = split_text(text, parent_config)
    return _build_parent_child(
        parents,
        child_config,
        splitter=split_text,
        adaptive=False,
    )


def split_parent_child(
    text: str, parent_config: SplitterConfig, child_config: SplitterConfig
) -> ParentChildResult:
    from rag_agentic.chunking.strategy import split

    parent_config = ensure_defaults(parent_config)
    child_config = ensure_defaults(child_config)
    parents = split(text, parent_config)
    return _build_parent_child(
        parents,
        child_config,
        splitter=split,
        adaptive=True,
    )


def split_parent_child_with_diagnostics(
    text: str, parent_config: SplitterConfig, child_config: SplitterConfig
) -> tuple[ParentChildResult, Diagnostics]:
    """Adaptive parent/child splitting with diagnostics for the parent pass."""
    from rag_agentic.chunking.strategy import split, split_with_diagnostics

    parent_config = ensure_defaults(parent_config)
    child_config = ensure_defaults(child_config)
    parents, diagnostics = split_with_diagnostics(text, parent_config)
    if not parents:
        return ParentChildResult(), diagnostics
    result = _build_parent_child(
        parents,
        child_config,
        splitter=split,
        adaptive=True,
    )
    return result, diagnostics


def _build_parent_child(
    parents: list[Chunk],
    child_config: SplitterConfig,
    *,
    splitter: Callable[[str, SplitterConfig], list[Chunk]],
    adaptive: bool,
) -> ParentChildResult:
    new_parents: list[Chunk] = []
    children: list[ChildChunk] = []
    budget = token_rune_budget(child_config)
    for parent in parents:
        subs = map_children_to_source(parent, splitter(parent.content, child_config))
        if adaptive:
            subs = [
                Chunk(
                    sub.content,
                    merge_breadcrumbs(parent.context_header, sub.context_header),
                    sub.seq,
                    sub.start,
                    sub.end,
                )
                for sub in subs
            ]
        if budget > 0:
            subs = enforce_chunk_budget(subs, budget)
        parent_index = -1
        if len(subs) > 1 or (len(subs) == 1 and subs[0].content != parent.content):
            parent_index = len(new_parents)
            new_parents.append(parent)
        for sub in subs:
            children.append(
                ChildChunk(
                    sub.content,
                    sub.context_header,
                    len(children),
                    sub.start,
                    sub.end,
                    parent_index,
                )
            )
    return ParentChildResult(tuple(new_parents), tuple(children))


__all__ = [
    "ChildChunk",
    "ParentChildResult",
    "map_children_to_source",
    "split_parent_child",
    "split_parent_child_with_diagnostics",
    "split_text_parent_child",
]
