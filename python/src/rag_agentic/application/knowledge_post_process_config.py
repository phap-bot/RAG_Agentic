"""Resolve post-process switches from KB defaults and document overrides."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from rag_agentic.application.knowledge_post_process_handler import (
    KnowledgePostProcessPolicy,
)
from rag_agentic.application.knowledge_process_config import (
    process_overrides_from_metadata,
    resolve_process_config,
)


def resolve_knowledge_post_process_policy(
    knowledge: Mapping[str, Any], kb: Mapping[str, Any]
) -> KnowledgePostProcessPolicy:
    """Resolve post-process switches through the shared Go-compatible config.

    Invalid or malformed document overrides are ignored as a whole, matching
    ``Knowledge.ProcessOverrides()`` at the post-process caller, which
    intentionally treats its parse error as no overrides.
    """
    indexing = _mapping(kb.get("indexing_strategy"))
    if indexing is None:
        # Go IndexingStrategy.Scan returns the legacy vector+keyword defaults
        # when the database column is NULL or contains invalid JSON.
        indexing = {"vector_enabled": True, "keyword_enabled": True}
    wiki_config = _mapping(kb.get("wiki_config")) or {}
    auto_tag_config = _mapping(kb.get("auto_tag_config")) or {}

    try:
        overrides = process_overrides_from_metadata(knowledge.get("metadata"))
    except ValueError:
        # The Go post-process entry intentionally treats ProcessOverrides
        # decode errors as absent overrides, retaining KB defaults.
        overrides = None
    config_kb = dict(kb)
    config_kb["indexing_strategy"] = indexing
    for key in (
        "chunking_config",
        "image_processing_config",
        "vlm_config",
        "asr_config",
        "question_generation_config",
        "extract_config",
    ):
        config_kb[key] = _mapping(kb.get(key)) or {}
    effective = resolve_process_config(config_kb, overrides)

    wiki_indexing_enabled = _bool(indexing.get("wiki_enabled"))
    wiki_auto_generate = wiki_config.get("auto_generate")
    wiki_auto_generate_enabled = wiki_indexing_enabled and (
        wiki_auto_generate is None or _bool(wiki_auto_generate)
    )
    return KnowledgePostProcessPolicy(
        summary_enabled=effective.summary_enabled,
        question_generation_enabled=effective.question_generation_config.enabled,
        needs_embedding_model=bool(
            _bool(indexing.get("vector_enabled"))
            or _bool(indexing.get("keyword_enabled"))
        ),
        graph_enabled=effective.graph_enabled,
        wiki_auto_generate_enabled=wiki_auto_generate_enabled,
        wiki_indexing_enabled=wiki_indexing_enabled,
        auto_tag_enabled=_bool(auto_tag_config.get("enabled")),
        knowledge_base_type=str(kb.get("type") or "document"),
        question_count=effective.question_generation_config.question_count,
    )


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


__all__ = ["resolve_knowledge_post_process_policy"]
