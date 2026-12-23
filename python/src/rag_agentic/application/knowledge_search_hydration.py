"""Search-hit hydration and context expansion.

This ports ``knowledgeBaseService.processSearchResultsAtRevisions``. Storage
access remains an injected batch-read protocol so tenant/shared-KB permission
checks stay with the repository adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
import json
import logging
from typing import Iterable, Mapping, Protocol, Sequence

from rag_agentic.application.knowledge_search import MAX_RETRIEVAL_POOL_SIZE
from rag_agentic.application.knowledge_search_fusion import SearchIndexHit
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.models.rerank_passage import PassageSource

logger = logging.getLogger(__name__)

MATCH_NEARBY = 2
MATCH_PARENT = 4
MATCH_RELATION = 5
PARSE_STATUS_CANCELLED = "cancelled"
SEARCHABLE_CHUNK_TYPES = frozenset(
    {
        "text",
        "summary",
        "table_column",
        "table_summary",
        "faq",
        "image_ocr",
        "image_caption",
        "image_vector",
    }
)
IMAGE_CHILD_CHUNK_TYPES = frozenset({"image_ocr", "image_caption", "image_vector"})


@dataclass(frozen=True, slots=True)
class KnowledgeRecord:
    """Minimal document fields required to construct a search hit."""

    id: str
    knowledge_base_id: str = ""
    parse_status: str = ""
    title: str = ""
    description: str = ""
    source: str = ""
    channel: str = ""
    filename: str = ""
    file_type: str = ""
    file_size: int = 0
    created_at: datetime | None = None
    metadata_json: str | bytes | Mapping[str, object] | None = None
    custom_metadata_json: str | bytes | Mapping[str, object] | None = None
    tenant_id: int = 0


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """Minimal chunk fields used by search-result hydration."""

    id: str
    knowledge_id: str
    content: str
    knowledge_base_id: str = ""
    content_revision: int = 0
    chunk_index: int = 0
    enabled: bool = True
    index_status: str = ""
    start_at: int = 0
    end_at: int = 0
    previous_chunk_id: str = ""
    next_chunk_id: str = ""
    chunk_type: str = "text"
    parent_chunk_id: str = ""
    relation_chunks_json: str | bytes | Sequence[str] | None = None
    metadata_json: str | bytes | Mapping[str, object] | None = None
    image_info_json: str = ""
    context_header: str = ""
    source_locators: tuple[Mapping[str, object], ...] = ()
    tenant_id: int = 0


@dataclass(frozen=True, slots=True)
class ImageInfoEnrichment:
    """Image metadata and scanned-page quote updates for one result."""

    image_info_json: str = ""
    source_locators: tuple[Mapping[str, object], ...] = ()


class KnowledgeSearchHydrationStorage(Protocol):
    """Batch-read boundary; adapters enforce tenant and shared-KB access."""

    def fetch_knowledge_by_ids(
        self, tenant_id: int, ids: Sequence[str]
    ) -> Sequence[KnowledgeRecord]: ...

    def fetch_chunks_by_ids(
        self, tenant_id: int, ids: Sequence[str]
    ) -> Sequence[ChunkRecord]: ...

    def enrich_image_info_only(
        self, results: Sequence[SearchHit]
    ) -> Mapping[str, ImageInfoEnrichment]: ...


class KnowledgeSearchHydrator:
    """Hydrate ranked index hits and attach parent/related/nearby context."""

    def __init__(self, storage: KnowledgeSearchHydrationStorage) -> None:
        self._storage = storage

    def process(
        self,
        tenant_id: int,
        candidates: Sequence[SearchIndexHit],
        primary_limit: int,
        skip_enrichment: bool,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> tuple[SearchHit, ...]:
        if tenant_id <= 0:
            raise ValueError("tenant_id must be positive")
        if not candidates or primary_limit <= 0:
            return ()

        pool = tuple(candidates[:MAX_RETRIEVAL_POOL_SIZE])
        knowledge_ids = _unique(hit.knowledge_id for hit in pool)
        knowledge_rows = self._storage.fetch_knowledge_by_ids(tenant_id, knowledge_ids)
        knowledge = {row.id: row for row in knowledge_rows}
        valid_candidates = tuple(
            hit
            for hit in pool
            if (record := knowledge.get(hit.knowledge_id)) is not None
            and record.parse_status != PARSE_STATUS_CANCELLED
        )
        if not valid_candidates:
            return ()

        chunk_rows = self._storage.fetch_chunks_by_ids(
            tenant_id, _unique(hit.chunk_id for hit in valid_candidates)
        )
        chunk_by_id = {row.id: row for row in chunk_rows}
        selected: list[SearchIndexHit] = []
        primary: list[ChunkRecord] = []
        chunk_map: dict[str, ChunkRecord] = {}
        selected_knowledge: dict[str, KnowledgeRecord] = {}
        seen_primary: set[str] = set()

        for hit in valid_candidates:
            chunk = chunk_by_id.get(hit.chunk_id)
            if not _is_searchable(chunk) or chunk.id in seen_primary:
                continue
            if expected_revisions is not None:
                expected = expected_revisions.get(chunk.id)
                if expected is not None and expected != chunk.content_revision:
                    continue
            selected.append(hit)
            primary.append(chunk)
            chunk_map[chunk.id] = chunk
            selected_knowledge[hit.knowledge_id] = knowledge[hit.knowledge_id]
            seen_primary.add(chunk.id)
            if len(selected) == primary_limit:
                break

        if not selected:
            return ()

        scores = {hit.chunk_id: hit.score for hit in selected}
        vector_scores = {hit.chunk_id: hit.vector_score for hit in selected}
        match_types = {hit.chunk_id: hit.match_type for hit in selected}
        matched_contents = {hit.chunk_id: hit.content for hit in selected}
        processed_ids = set(chunk_map)

        if not skip_enrichment:
            additional_ids = _collect_enrichment_ids(
                primary, scores, match_types, processed_ids
            )
            if additional_ids:
                try:
                    additional = self._storage.fetch_chunks_by_ids(tenant_id, additional_ids)
                except Exception:
                    logger.warning("failed to fetch search context chunks", exc_info=True)
                else:
                    for row in additional:
                        chunk_map[row.id] = row
                    if any(row.chunk_type in IMAGE_CHILD_CHUNK_TYPES for row in primary):
                        parent_ids = _collect_parent_ids(
                            additional, scores, match_types, processed_ids
                        )
                        if parent_ids:
                            try:
                                parents = self._storage.fetch_chunks_by_ids(tenant_id, parent_ids)
                            except Exception:
                                logger.warning(
                                    "failed to fetch second-level search parents",
                                    exc_info=True,
                                )
                            else:
                                for row in parents:
                                    chunk_map[row.id] = row

        results: list[SearchHit] = []
        added: set[str] = set()
        for hit in selected:
            chunk = chunk_map.get(hit.chunk_id)
            if not _is_searchable(chunk) or chunk.id in added:
                continue
            record = selected_knowledge.get(chunk.knowledge_id)
            if record is None:
                logger.warning("knowledge missing for hydrated chunk %s", chunk.id)
                continue
            results.append(
                _build_search_hit(
                    chunk,
                    record,
                    scores.get(chunk.id, 0.0),
                    match_types.get(chunk.id, 0),
                    matched_contents.get(chunk.id, ""),
                    vector_scores.get(chunk.id, 0.0),
                )
            )
            added.add(chunk.id)

        if not skip_enrichment:
            # Go's source map iteration is nondeterministic. Preserve repository
            # batch order here so callers receive stable, testable output.
            for chunk in chunk_map.values():
                if chunk.id in added or not _is_searchable(chunk):
                    continue
                record = selected_knowledge.get(chunk.knowledge_id)
                match_type = match_types.get(chunk.id)
                if record is None or match_type is None:
                    continue
                score = scores.get(chunk.id, 0.0)
                results.append(
                    _build_search_hit(
                        chunk,
                        record,
                        score if score > 0 else 0.0,
                        match_type,
                        matched_contents.get(chunk.id, ""),
                        vector_scores.get(chunk.id, 0.0),
                    )
                )

        try:
            image_info = self._storage.enrich_image_info_only(results)
        except Exception:
            logger.warning("failed to enrich search image info", exc_info=True)
        else:
            updated: list[SearchHit] = []
            for result in results:
                enrichment = image_info.get(result.id)
                if enrichment is None:
                    updated.append(result)
                    continue
                image_json = result.image_info_json or enrichment.image_info_json
                locators = enrichment.source_locators or result.source_locators
                updated.append(
                    replace(
                        result,
                        image_info_json=image_json,
                        passage=replace(result.passage, image_info_json=image_json),
                        source_locators=locators,
                    )
                )
            results = updated
        return tuple(results)


def _is_searchable(chunk: ChunkRecord | None) -> bool:
    return bool(
        chunk is not None
        and chunk.enabled
        and chunk.index_status not in {"processing", "failed"}
        and chunk.chunk_type in SEARCHABLE_CHUNK_TYPES
    )


def _collect_enrichment_ids(
    chunks: Sequence[ChunkRecord],
    scores: dict[str, float],
    match_types: dict[str, int],
    processed: set[str],
) -> list[str]:
    ids: list[str] = []
    for chunk in chunks:
        parent = chunk.parent_chunk_id
        if parent and parent not in processed:
            ids.append(parent)
            processed.add(parent)
            scores[parent] = scores.get(chunk.id, 0.0)
            match_types[parent] = MATCH_PARENT
        for related in _related_chunk_ids(chunk.relation_chunks_json):
            if related not in processed:
                ids.append(related)
                processed.add(related)
                match_types[related] = MATCH_RELATION
        if chunk.chunk_type == "text":
            for nearby in (chunk.next_chunk_id, chunk.previous_chunk_id):
                if nearby and nearby not in processed:
                    ids.append(nearby)
                    processed.add(nearby)
                    match_types[nearby] = MATCH_NEARBY
    return ids


def _collect_parent_ids(
    chunks: Sequence[ChunkRecord],
    scores: dict[str, float],
    match_types: dict[str, int],
    processed: set[str],
) -> list[str]:
    ids: list[str] = []
    for chunk in chunks:
        parent = chunk.parent_chunk_id
        if parent and parent not in processed:
            ids.append(parent)
            processed.add(parent)
            scores[parent] = scores.get(chunk.id, 0.0)
            match_types[parent] = MATCH_PARENT
    return ids


def _related_chunk_ids(value: str | bytes | Sequence[str] | None) -> tuple[str, ...]:
    if value is None or value == "" or value == b"":
        return ()
    try:
        decoded = json.loads(value) if isinstance(value, (str, bytes)) else value
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return ()
    if not isinstance(decoded, (list, tuple)) or not all(
        isinstance(item, str) for item in decoded
    ):
        return ()
    return tuple(decoded)


def _build_search_hit(
    chunk: ChunkRecord,
    knowledge: KnowledgeRecord,
    score: float,
    match_type: int,
    matched_content: str,
    vector_score: float,
) -> SearchHit:
    metadata = _metadata_map(knowledge.metadata_json)
    passage = PassageSource(
        content=chunk.content,
        knowledge_title=knowledge.title,
        context_header=chunk.context_header,
        chunk_type=chunk.chunk_type,
        image_info_json=chunk.image_info_json,
        chunk_metadata_json=_json_text(chunk.metadata_json),
        result_id=chunk.id,
    )
    return SearchHit(
        id=chunk.id,
        passage=passage,
        score=score,
        match_type=match_type,
        vector_score=vector_score,
        knowledge_id=chunk.knowledge_id,
        knowledge_source=knowledge.source,
        metadata=metadata,
        content_revision=chunk.content_revision,
        chunk_index=chunk.chunk_index,
        start_at=chunk.start_at,
        end_at=chunk.end_at,
        seq=chunk.chunk_index,
        knowledge_title=knowledge.title,
        knowledge_filename=knowledge.filename,
        knowledge_channel=knowledge.channel,
        knowledge_description=knowledge.description,
        knowledge_custom_metadata=_custom_metadata_text(knowledge.custom_metadata_json),
        chunk_type=chunk.chunk_type,
        parent_chunk_id=chunk.parent_chunk_id,
        image_info_json=chunk.image_info_json,
        chunk_metadata_json=_json_text(chunk.metadata_json),
        context_header=chunk.context_header,
        matched_content=matched_content,
        knowledge_base_id=knowledge.knowledge_base_id or chunk.knowledge_base_id,
        source_locators=chunk.source_locators,
        matched_images=_matched_image_refs(
            chunk.id,
            knowledge.knowledge_base_id or chunk.knowledge_base_id,
            chunk.chunk_type,
            match_type,
            chunk.image_info_json,
        ),
    )


def _matched_image_refs(
    chunk_id: str,
    knowledge_base_id: str,
    chunk_type: str,
    match_type: int,
    image_info: str,
) -> tuple[Mapping[str, str], ...]:
    if chunk_type != "image_vector" or match_type == 3 or not image_info:
        return ()
    try:
        infos = json.loads(image_info)
    except (json.JSONDecodeError, TypeError):
        return ()
    if not isinstance(infos, list) or not infos or not isinstance(infos[0], Mapping):
        return ()
    url = infos[0].get("url") or infos[0].get("original_url")
    if not isinstance(url, str) or not url.strip():
        return ()
    return ({"chunk_id": chunk_id, "knowledge_base_id": knowledge_base_id, "url": url.strip()},)


def _metadata_map(value: str | bytes | Mapping[str, object] | None) -> Mapping[str, str] | None:
    if value is None or value == "" or value == b"":
        return {}
    try:
        decoded = json.loads(value) if isinstance(value, (str, bytes)) else value
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return None
    if decoded is None:
        return {}
    if not isinstance(decoded, Mapping):
        return None
    return {str(key): _go_string(item) for key, item in decoded.items()}


def _custom_metadata_text(
    value: str | bytes | Mapping[str, object] | None,
) -> str:
    if value is None or value == "" or value == b"":
        return ""
    try:
        decoded = json.loads(value) if isinstance(value, (str, bytes)) else value
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError):
        return ""
    if not isinstance(decoded, Mapping):
        return ""
    lines = []
    for key in sorted(decoded):
        item = decoded[key]
        if item is None:
            continue
        key_text = str(key).strip()
        item_text = _go_string(item).strip()
        if key_text and item_text:
            lines.append(f"{key_text}: {item_text}")
    return "\n".join(lines)


def _go_string(value: object) -> str:
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        entries = " ".join(
            f"{key}:{_go_string(value[key])}" for key in sorted(value)
        )
        return f"map[{entries}]"
    if isinstance(value, list):
        return "[" + " ".join(_go_string(item) for item in value) + "]"
    return str(value)


def _json_text(value: str | bytes | Mapping[str, object] | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unique(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result
