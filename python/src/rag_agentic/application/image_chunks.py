"""Image-derived chunk construction, ported from Go image_multimodal.go.

The builder stays independent of repositories and retrieval engines so the
same chunk contract can be used by the Python worker and parity tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class ImageChunkContext:
    """Identity and source location inherited from the parent text chunk."""

    tenant_id: int
    knowledge_id: str
    knowledge_base_id: str
    parent_chunk_id: str
    source_locators: Sequence[Mapping[str, Any]] = field(default_factory=tuple)


def build_image_child_chunks(
    context: ImageChunkContext,
    image_info: Mapping[str, Any],
    *,
    caption: str = "",
    ocr_text: str = "",
    now: datetime | None = None,
    id_factory: Callable[[], str] | None = None,
) -> list[dict[str, Any]]:
    """Build OCR and caption child chunks in Go's stable creation order.

    Empty strings do not produce chunks; whitespace is meaningful and is
    preserved, matching Go's ``value != ""`` checks. Both children receive
    identical serialized image metadata and inherited source locators.
    """
    timestamp = now or datetime.now(timezone.utc)
    new_id = id_factory or (lambda: str(uuid4()))
    image_info_json = json.dumps([dict(image_info)], ensure_ascii=False, separators=(",", ":"))
    locators = [deepcopy(dict(locator)) for locator in context.source_locators]
    chunks: list[dict[str, Any]] = []

    for chunk_type, content in (("image_ocr", ocr_text), ("image_caption", caption)):
        if content == "":
            continue
        chunk: dict[str, Any] = {
            "id": new_id(),
            "tenant_id": context.tenant_id,
            "knowledge_id": context.knowledge_id,
            "knowledge_base_id": context.knowledge_base_id,
            "content": content,
            "chunk_type": chunk_type,
            "parent_chunk_id": context.parent_chunk_id,
            "is_enabled": True,
            "flags": 1,
            "image_info": image_info_json,
            "created_at": timestamp,
            "updated_at": timestamp,
        }
        if locators:
            chunk["source_locators"] = deepcopy(locators)
        chunks.append(chunk)
    return chunks
