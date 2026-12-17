"""Resolve post-process switches from KB defaults and document overrides."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessPolicy,
)


def resolve_knowledge_post_process_policy(
    knowledge: Mapping[str, Any], kb: Mapping[str, Any]
) -> KnowledgePostProcessPolicy:
    """Port the enrichment-relevant subset of Go ``ResolveProcessConfig``.

    Invalid or malformed document overrides are ignored as a whole, matching
    ``Knowledge.ProcessOverrides()`` at the post-process caller, which
    intentionally treats its parse error as no overrides.
    """
    indexing = _mapping(kb.get("indexing_strategy"))
    if indexing is None:
        # Go IndexingStrategy.Scan returns the legacy vector+keyword defaults
        # when the database column is NULL or contains invalid JSON.
        indexing = {"vector_enabled": True, "keyword_enabled": True}
    question_config = _mapping(kb.get("question_generation_config")) or {}
    extract_config = _mapping(kb.get("extract_config")) or {}
    wiki_config = _mapping(kb.get("wiki_config")) or {}
    auto_tag_config = _mapping(kb.get("auto_tag_config")) or {}

    summary_enabled = True
    question_enabled = _bool(question_config.get("enabled"))
    question_count = _int(question_config.get("question_count"))
    graph_enabled = _bool(indexing.get("graph_enabled")) and _bool(
        extract_config.get("enabled")
    )

    overrides = _process_overrides(knowledge.get("metadata"))
    if overrides is not None:
        if "summary_enabled" in overrides:
            summary_enabled = overrides["summary_enabled"]
        question_override = overrides.get("question_generation_config")
        if isinstance(question_override, Mapping):
            question_enabled = _bool(question_override.get("enabled"))
            question_count = _int(question_override.get("question_count"))
        if "graph_enabled" in overrides:
            graph_enabled = overrides["graph_enabled"]

    wiki_indexing_enabled = _bool(indexing.get("wiki_enabled"))
    wiki_auto_generate = wiki_config.get("auto_generate")
    wiki_auto_generate_enabled = wiki_indexing_enabled and (
        wiki_auto_generate is None or _bool(wiki_auto_generate)
    )
    return KnowledgePostProcessPolicy(
        summary_enabled=summary_enabled,
        question_generation_enabled=question_enabled,
        needs_embedding_model=bool(
            _bool(indexing.get("vector_enabled"))
            or _bool(indexing.get("keyword_enabled"))
        ),
        graph_enabled=graph_enabled,
        wiki_auto_generate_enabled=wiki_auto_generate_enabled,
        wiki_indexing_enabled=wiki_indexing_enabled,
        auto_tag_enabled=_bool(auto_tag_config.get("enabled")),
        knowledge_base_type=str(kb.get("type") or "document"),
        question_count=question_count,
    )


def _process_overrides(raw_metadata: Any) -> Mapping[str, Any] | None:
    metadata = _mapping(raw_metadata)
    if metadata is None:
        return None
    raw = metadata.get("process_overrides")
    if raw is None:
        return None
    overrides = _mapping(raw)
    if overrides is None:
        return None
    for key in ("summary_enabled", "graph_enabled"):
        if key in overrides and not isinstance(overrides[key], bool):
            return None
    question = overrides.get("question_generation_config")
    if question is not None:
        question = _mapping(question)
        if question is None:
            return None
        if "enabled" in question and not isinstance(question["enabled"], bool):
            return None
        if "question_count" in question and not _valid_int(question["question_count"]):
            return None
        overrides = dict(overrides)
        overrides["question_generation_config"] = question
    return overrides


def _mapping(value: Any) -> Mapping[str, Any] | None:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, (bytes, str)):
        try:
            decoded = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        return decoded if isinstance(decoded, Mapping) else None
    return None


def _bool(value: Any) -> bool:
    return value if isinstance(value, bool) else False


def _valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int(value: Any) -> int:
    return value if _valid_int(value) else 0


__all__ = ["resolve_knowledge_post_process_policy"]
