"""Deduplicate chat-search hits without discarding image evidence.

Ports ``removeDuplicateResults`` from ``internal/application/service/chat_pipeline/search.go``
and image-evidence inheritance from Tencent/WeKnora's
``internal/searchutil/image_evidence.go`` (see LICENSE).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import hashlib
import json

from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import validate_image_info

MATCH_TYPE_HISTORY = 3
IMAGE_VECTOR_CHUNK_TYPE = "image_vector"
IMAGE_VECTOR_MATCH_METADATA_KEY = "image_vector_match"
IMAGE_KEEP_METADATA_KEY = "kept_by"
IMAGE_KEEP_REASON = "image_vector"


def build_content_signature(content: str) -> str:
    """Return Go-compatible MD5 for lowercase, whitespace-collapsed content."""
    normalized = " ".join(content.lower().split())
    if not normalized:
        return ""
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def is_image_evidence(result: SearchHit | None) -> bool:
    """Whether a hit is backed by its own image-vector match."""
    if result is None:
        return False
    metadata = result.metadata or {}
    return (
        bool(result.matched_images)
        or result.chunk_type == IMAGE_VECTOR_CHUNK_TYPE
        or metadata.get(IMAGE_VECTOR_MATCH_METADATA_KEY) == "true"
        or metadata.get(IMAGE_KEEP_METADATA_KEY) == IMAGE_KEEP_REASON
    )


def capture_image_evidence(result: SearchHit | None) -> SearchHit | None:
    """Freeze the image vector's own storage address before merge rewrites it."""
    if (
        result is None
        or result.matched_images
        or result.chunk_type != IMAGE_VECTOR_CHUNK_TYPE
        or result.match_type == MATCH_TYPE_HISTORY
        or not result.image_info_json
    ):
        return result
    try:
        image_info = json.loads(result.image_info_json)
    except (json.JSONDecodeError, TypeError):
        return result
    if not isinstance(image_info, list) or not image_info or not isinstance(image_info[0], Mapping):
        return result
    try:
        for item in image_info:
            if not isinstance(item, Mapping):
                return result
            validate_image_info(dict(item))
    except (TypeError, ValueError):
        return result
    url = image_info[0].get("url") or image_info[0].get("original_url")
    if not isinstance(url, str) or not url.strip():
        return result
    matched = (
        {
            "chunk_id": result.id,
            "knowledge_base_id": result.knowledge_base_id,
            "url": url.strip(),
        },
    )
    return replace(result, matched_images=matched)


def inherit_image_evidence(kept: SearchHit, dropped: SearchHit) -> SearchHit:
    """Carry only image-vector evidence from a content-duplicate into its survivor."""
    if not is_image_evidence(dropped):
        return kept
    kept = capture_image_evidence(kept) or kept
    dropped = capture_image_evidence(dropped) or dropped

    matched_images = [dict(image) for image in kept.matched_images]
    for image in dropped.matched_images:
        if image not in matched_images:
            matched_images.append(dict(image))
    metadata = dict(kept.metadata or {})
    metadata[IMAGE_VECTOR_MATCH_METADATA_KEY] = "true"
    return replace(
        kept,
        matched_images=tuple(matched_images),
        metadata=metadata,
    )


def deduplicate_chat_results(results: Sequence[SearchHit]) -> tuple[SearchHit, ...]:
    """Keep first IDs and first normalized content, merging duplicate image proof.

    Parent IDs are intentionally not a deduplication key: sibling chunks under
    the same parent may contain different evidence. ID duplicates are removed
    before content-signature checks, matching the Go pipeline's precedence.
    """
    seen_ids: set[str] = set()
    signature_to_index: dict[str, int] = {}
    unique: list[SearchHit] = []
    for result in results:
        if result.id in seen_ids:
            continue
        signature = build_content_signature(result.passage.content)
        if signature:
            first_index = signature_to_index.get(signature)
            if first_index is not None:
                unique[first_index] = inherit_image_evidence(unique[first_index], result)
                continue
            signature_to_index[signature] = len(unique)
        seen_ids.add(result.id)
        unique.append(result)
    return tuple(unique)


__all__ = [
    "IMAGE_KEEP_METADATA_KEY",
    "IMAGE_KEEP_REASON",
    "IMAGE_VECTOR_CHUNK_TYPE",
    "IMAGE_VECTOR_MATCH_METADATA_KEY",
    "MATCH_TYPE_HISTORY",
    "build_content_signature",
    "capture_image_evidence",
    "deduplicate_chat_results",
    "inherit_image_evidence",
    "is_image_evidence",
]
