"""SQLAlchemy batch storage for tenant and shared-KB search hydration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import html
import json
import logging
import re

from sqlalchemy import BigInteger, Boolean, Column, DateTime, Integer, MetaData, String, Table, Text, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON
from typing import Protocol

from rag_agentic.application.knowledge_search_hydration import (
    ChunkRecord,
    ImageInfoEnrichment,
    KnowledgeRecord,
)
from rag_agentic.application.knowledge_search_service import SearchHit
from rag_agentic.application.knowledge_search_plan import KnowledgeBaseSearchInfo

logger = logging.getLogger(__name__)
metadata = MetaData()
_json_type = JSON().with_variant(JSONB(), "postgresql")

search_knowledges = Table(
    "knowledges",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("parse_status", String(32), nullable=False),
    Column("title", Text, nullable=False),
    Column("description", Text, nullable=False),
    Column("source", Text, nullable=False),
    Column("channel", String(50), nullable=False),
    Column("file_name", Text, nullable=False),
    Column("file_type", String(64), nullable=True, default=""),
    Column("file_size", BigInteger, nullable=True, default=0),
    Column("created_at", DateTime(timezone=True), nullable=True),
    Column("enable_status", String(16), nullable=True, default="enabled"),
    Column("metadata", _json_type),
    Column("custom_metadata", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)

search_chunks = Table(
    "chunks",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("knowledge_id", String(36), nullable=False),
    Column("knowledge_base_id", String(36), nullable=False),
    Column("content", Text, nullable=False),
    Column("content_revision", Integer, nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("is_enabled", Boolean, nullable=False),
    Column("index_status", String(16), nullable=False),
    Column("start_at", Integer, nullable=False),
    Column("end_at", Integer, nullable=False),
    Column("pre_chunk_id", String(36), nullable=False),
    Column("next_chunk_id", String(36), nullable=False),
    Column("chunk_type", String(32), nullable=False),
    Column("parent_chunk_id", String(36), nullable=False),
    Column("relation_chunks", _json_type),
    Column("metadata", _json_type),
    Column("image_info", Text, nullable=False),
    Column("context_header", Text, nullable=False),
    Column("source_locators", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)

knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("name", String(255), nullable=True),
    Column("description", Text, nullable=True),
    Column("type", String(32)),
    Column("is_temporary", Boolean, nullable=True),
    Column("embedding_model_id", String(64)),
    Column("indexing_strategy", _json_type),
    Column("extract_config", _json_type),
    Column("question_generation_config", _json_type),
    Column("generated_profile", _json_type),
    Column("vector_store_id", String(36)),
    Column("image_processing_config", _json_type),
    Column("deleted_at", DateTime(timezone=True)),
)


class KnowledgeSearchReadAuthorizer(Protocol):
    """Caller-bound KB read check; implementations must enforce exact grants."""

    def can_read(self, knowledge_base_id: str, owner_tenant_id: int) -> bool: ...


class KnowledgeSearchStorageError(RuntimeError):
    """A batch read failed while hydrating search results."""


class KnowledgeSearchCatalogCancelledError(InterruptedError):
    """The caller cancelled a KB catalog read before it completed."""


class SQLKnowledgeBaseSearchCatalog:
    """Load tenant-agnostic KB search metadata before caller authorization.

    The query intentionally does not filter by tenant so organization-shared
    KBs can be loaded. The candidate coordinator must authorize every row
    before it resolves a model or vector store.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
    ) -> None:
        self._sessions = sessions

    def get_by_ids(
        self,
        knowledge_base_ids: Sequence[str],
        *,
        cancellation_event=None,
    ) -> tuple[KnowledgeBaseSearchInfo, ...]:
        if not knowledge_base_ids:
            return ()
        _raise_catalog_cancelled(cancellation_event)
        try:
            with self._sessions() as session:
                rows = (
                    session.execute(
                        select(knowledge_bases).where(
                            knowledge_bases.c.id.in_(tuple(dict.fromkeys(knowledge_base_ids))),
                            knowledge_bases.c.deleted_at.is_(None),
                        )
                    )
                    .mappings()
                    .all()
                )
        except Exception as exc:
            raise KnowledgeSearchStorageError("load knowledge-base search metadata") from exc
        _raise_catalog_cancelled(cancellation_event)

        output = []
        for row in rows:
            indexing = _indexing_strategy_object(row["indexing_strategy"])
            question_generation = _search_config_object(
                row["question_generation_config"], "question_generation_config"
            )
            image_processing = _search_config_object(
                row["image_processing_config"], "image_processing_config"
            )
            model_id = str(row["embedding_model_id"] or "")
            output.append(
                KnowledgeBaseSearchInfo(
                    id=str(row["id"]),
                    tenant_id=int(row["tenant_id"]),
                    knowledge_type=str(row["type"] or "document"),
                    embedding_model_id=model_id,
                    vector_enabled=_search_config_bool(
                        indexing, "vector_enabled", "indexing_strategy"
                    ),
                    keyword_enabled=_search_config_bool(
                        indexing, "keyword_enabled", "indexing_strategy"
                    ),
                    question_generation_enabled=_search_config_bool(
                        question_generation,
                        "enabled",
                        "question_generation_config",
                    ),
                    vector_store_id=row["vector_store_id"] or None,
                    embedding_identity=model_id,
                    embedding_dimension=0,
                    image_vector_enabled=_search_config_bool(
                        image_processing,
                        "image_vector_enabled",
                        "image_processing_config",
                    ),
                )
            )
        return tuple(output)


def _search_config_object(
    value: object,
    field_name: str,
    *,
    default: Mapping[str, object] | None = None,
    invalid_uses_default: bool = False,
) -> Mapping[str, object]:
    if value is None:
        return default or {}
    if isinstance(value, Mapping):
        return value
    try:
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        decoded = json.loads(value) if isinstance(value, str) else value
    except (UnicodeDecodeError, json.JSONDecodeError):
        if invalid_uses_default:
            return default or {}
        raise KnowledgeSearchStorageError(f"invalid {field_name} JSON")
    if isinstance(decoded, Mapping):
        return decoded
    if invalid_uses_default:
        return default or {}
    raise KnowledgeSearchStorageError(f"{field_name} must be a JSON object")


def _search_config_bool(
    config: Mapping[str, object], key: str, field_name: str
) -> bool:
    value = config.get(key, False)
    if type(value) is not bool:
        raise KnowledgeSearchStorageError(
            f"{field_name}.{key} must be a boolean"
        )
    return value


def _indexing_strategy_object(value: object) -> Mapping[str, object]:
    default = {"vector_enabled": True, "keyword_enabled": True}
    try:
        parsed = _search_config_object(
            value,
            "indexing_strategy",
            default=default,
            invalid_uses_default=True,
        )
        for key in (
            "vector_enabled",
            "keyword_enabled",
            "wiki_enabled",
            "graph_enabled",
        ):
            if key in parsed and type(parsed[key]) is not bool:
                return default
        return parsed
    except KnowledgeSearchStorageError:
        return default


def _raise_catalog_cancelled(cancellation_event) -> None:
    if cancellation_event is not None and cancellation_event.is_set():
        raise KnowledgeSearchCatalogCancelledError("knowledge-base catalog lookup cancelled")


class SQLKnowledgeSearchHydrationStorage:
    """Read search rows in batches while applying caller-bound KB access.

    ``authorizer`` must already be scoped to the authenticated caller and
    operation. The execution tenant alone never grants access to a shared KB.
    """

    def __init__(
        self,
        sessions: sessionmaker[Session],
        authorizer: KnowledgeSearchReadAuthorizer | Callable[[str, int], bool],
    ) -> None:
        self._sessions = sessions
        self._authorizer = authorizer

    def fetch_knowledge_by_ids(
        self, tenant_id: int, ids: Sequence[str]
    ) -> tuple[KnowledgeRecord, ...]:
        if not ids:
            return ()
        ordered_ids = _unique(ids)
        try:
            with self._sessions() as session:
                own_rows = session.execute(
                    select(search_knowledges).where(
                        search_knowledges.c.tenant_id == tenant_id,
                        search_knowledges.c.id.in_(ordered_ids),
                        search_knowledges.c.deleted_at.is_(None),
                    )
                ).mappings().all()
                own_by_id = {row["id"]: row for row in own_rows}
                missing = [item for item in ordered_ids if item not in own_by_id]
                shared_rows = (
                    session.execute(
                        select(search_knowledges).where(
                            search_knowledges.c.id.in_(missing),
                            search_knowledges.c.deleted_at.is_(None),
                        )
                    ).mappings().all()
                    if missing
                    else ()
                )
        except Exception as exc:
            raise KnowledgeSearchStorageError("fetch search knowledge rows") from exc

        by_id = dict(own_by_id)
        by_id.update({row["id"]: row for row in shared_rows if row["id"] not in by_id})
        return tuple(
            _knowledge_record(by_id[identifier])
            for identifier in ordered_ids
            if identifier in by_id and self._can_read(by_id[identifier])
        )

    def fetch_chunks_by_ids(
        self, tenant_id: int, ids: Sequence[str]
    ) -> tuple[ChunkRecord, ...]:
        if not ids:
            return ()
        ordered_ids = _unique(ids)
        try:
            with self._sessions() as session:
                own_rows = session.execute(
                    select(search_chunks).where(
                        search_chunks.c.tenant_id == tenant_id,
                        search_chunks.c.id.in_(ordered_ids),
                        search_chunks.c.deleted_at.is_(None),
                    )
                ).mappings().all()
                own_by_id = {row["id"]: row for row in own_rows}
                # A tenant-owned row that fails authorization is not replaced
                # by a same-ID cross-tenant row, matching the Go found-set.
                missing = [item for item in ordered_ids if item not in own_by_id]
                shared_rows = (
                    session.execute(
                        select(search_chunks).where(
                            search_chunks.c.id.in_(missing),
                            search_chunks.c.deleted_at.is_(None),
                        )
                    ).mappings().all()
                    if missing
                    else ()
                )
        except Exception as exc:
            raise KnowledgeSearchStorageError("fetch search chunk rows") from exc

        by_id = dict(own_by_id)
        by_id.update({row["id"]: row for row in shared_rows if row["id"] not in by_id})
        return tuple(
            _chunk_record(by_id[identifier])
            for identifier in ordered_ids
            if identifier in by_id and self._can_read(by_id[identifier])
        )

    def fetch_chunks_by_parent_ids(
        self, tenant_id: int, parent_ids: Sequence[str]
    ) -> tuple[ChunkRecord, ...]:
        """Fetch authorized children for citation reconstruction in shared KBs."""
        if not parent_ids:
            return ()
        ordered_ids = _unique(parent_ids)
        try:
            with self._sessions() as session:
                rows = (
                    session.execute(
                        select(search_chunks).where(
                            search_chunks.c.parent_chunk_id.in_(ordered_ids),
                            search_chunks.c.deleted_at.is_(None),
                        )
                    )
                    .mappings()
                    .all()
                )
        except Exception as exc:
            raise KnowledgeSearchStorageError("fetch citation source chunks") from exc
        return tuple(
            _chunk_record(row)
            for row in rows
            if self._can_read(row)
        )

    def enrich_image_info_only(self, results: Sequence[SearchHit]) -> Mapping[str, str]:
        """Return image info from enabled OCR/caption descendants in two batches."""
        if not results:
            return {}
        result_by_id: dict[str, SearchHit] = {}
        for result in results:
            if not result.image_info_json or _scanned_pages_only(result.source_locators):
                result_by_id.setdefault(result.id, result)
        if not result_by_id:
            return {}

        try:
            children = self._children_for_parent_ids(tuple(result_by_id))
            text_children = [
                row for row in children if row["is_enabled"] and row["chunk_type"] == "text"
            ]
            text_to_parent = {row["id"]: row["parent_chunk_id"] for row in text_children}
            grandchildren = (
                self._children_for_parent_ids(tuple(text_to_parent)) if text_to_parent else ()
            )
        except Exception as exc:
            raise KnowledgeSearchStorageError("fetch search image children") from exc

        infos_by_parent: dict[str, dict[str, dict[str, object]]] = {}
        page_quotes: dict[str, dict[int, str]] = {}

        def add_info(parent_id: str, raw: object) -> None:
            if not isinstance(raw, str) or not raw:
                return
            try:
                infos = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return
            if not isinstance(infos, list):
                return
            target = infos_by_parent.setdefault(parent_id, {})
            for info in infos:
                if not isinstance(info, dict):
                    continue
                key = info.get("url") or info.get("original_url")
                if not isinstance(key, str) or not key:
                    continue
                current = target.get(key)
                if current is None:
                    target[key] = dict(info)
                else:
                    for field in ("ocr_text", "caption"):
                        if info.get(field):
                            current[field] = info[field]

        def add_page_quote(parent_id: str, row: Mapping[str, object]) -> None:
            quote = _clean_source_quote(str(row["content"] or ""))
            if not quote:
                return
            locators = row["source_locators"]
            if not isinstance(locators, (list, tuple)):
                return
            for locator in locators:
                if not isinstance(locator, Mapping):
                    continue
                page = locator.get("page")
                if (
                    locator.get("type") != "pdf"
                    or not isinstance(page, int)
                    or isinstance(page, bool)
                    or page <= 0
                ):
                    continue
                quotes = page_quotes.setdefault(parent_id, {})
                if page not in quotes or row["chunk_type"] == "image_ocr":
                    quotes[page] = quote

        for row in children:
            if row["is_enabled"] and row["chunk_type"] in {"image_ocr", "image_caption"}:
                add_info(row["parent_chunk_id"], row["image_info"])
                add_page_quote(row["parent_chunk_id"], row)
        for row in grandchildren:
            parent_id = text_to_parent.get(row["parent_chunk_id"])
            if (
                parent_id
                and row["is_enabled"]
                and row["chunk_type"] in {"image_ocr", "image_caption"}
            ):
                add_info(parent_id, row["image_info"])
                add_page_quote(parent_id, row)

        enriched: dict[str, ImageInfoEnrichment] = {}
        for parent_id, result in result_by_id.items():
            images = infos_by_parent.get(parent_id, {})
            image_json = ""
            if images:
                image_json = json.dumps(
                    [images[key] for key in sorted(images)],
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            locators = _with_page_quotes(result.source_locators, page_quotes.get(parent_id, {}))
            if image_json or locators != result.source_locators:
                enriched[parent_id] = ImageInfoEnrichment(image_json, locators)
        return enriched

    def _children_for_parent_ids(self, parent_ids: Sequence[str]):
        if not parent_ids:
            return ()
        with self._sessions() as session:
            return session.execute(
                select(
                    search_chunks.c.id,
                    search_chunks.c.parent_chunk_id,
                    search_chunks.c.chunk_type,
                    search_chunks.c.is_enabled,
                    search_chunks.c.content,
                    search_chunks.c.image_info,
                    search_chunks.c.source_locators,
                ).where(
                    search_chunks.c.parent_chunk_id.in_(parent_ids),
                    search_chunks.c.deleted_at.is_(None),
                )
            ).mappings().all()

    def _can_read(self, row: Mapping[str, object]) -> bool:
        kb_id = str(row["knowledge_base_id"] or "")
        owner_tenant_id = int(row["tenant_id"] or 0)
        if not kb_id or owner_tenant_id <= 0:
            return False
        try:
            if callable(self._authorizer):
                return bool(self._authorizer(kb_id, owner_tenant_id))
            return bool(self._authorizer.can_read(kb_id, owner_tenant_id))
        except Exception:
            logger.warning("search KB read authorization failed", exc_info=True)
            return False


def _knowledge_record(row: Mapping[str, object]) -> KnowledgeRecord:
    return KnowledgeRecord(
        id=str(row["id"]),
        knowledge_base_id=str(row["knowledge_base_id"] or ""),
        parse_status=str(row["parse_status"] or ""),
        title=str(row["title"] or ""),
        description=str(row["description"] or ""),
        source=str(row["source"] or ""),
        channel=str(row["channel"] or ""),
        filename=str(row["file_name"] or ""),
        file_type=str(row["file_type"] or ""),
        file_size=int(row["file_size"] or 0),
        created_at=row["created_at"],
        metadata_json=_mapping_value(row["metadata"]),
        custom_metadata_json=_mapping_value(row["custom_metadata"]),
        tenant_id=int(row["tenant_id"] or 0),
    )


def _chunk_record(row: Mapping[str, object]) -> ChunkRecord:
    relation_chunks = row["relation_chunks"]
    if isinstance(relation_chunks, list):
        relation_chunks = tuple(item for item in relation_chunks if isinstance(item, str))
    locators = row["source_locators"]
    if not isinstance(locators, (list, tuple)):
        locators = ()
    return ChunkRecord(
        id=str(row["id"]),
        knowledge_id=str(row["knowledge_id"] or ""),
        content=str(row["content"] or ""),
        knowledge_base_id=str(row["knowledge_base_id"] or ""),
        content_revision=int(row["content_revision"] or 0),
        chunk_index=int(row["chunk_index"] or 0),
        enabled=bool(row["is_enabled"]),
        index_status=str(row["index_status"] or ""),
        start_at=int(row["start_at"] or 0),
        end_at=int(row["end_at"] or 0),
        previous_chunk_id=str(row["pre_chunk_id"] or ""),
        next_chunk_id=str(row["next_chunk_id"] or ""),
        chunk_type=str(row["chunk_type"] or ""),
        parent_chunk_id=str(row["parent_chunk_id"] or ""),
        relation_chunks_json=relation_chunks,
        metadata_json=_mapping_value(row["metadata"]),
        image_info_json=str(row["image_info"] or ""),
        context_header=str(row["context_header"] or ""),
        source_locators=tuple(item for item in locators if isinstance(item, Mapping)),
        tenant_id=int(row["tenant_id"] or 0),
    )


def _mapping_value(value: object) -> str | bytes | Mapping[str, object] | None:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return value
    return None


def _unique(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _scanned_pages_only(locators: Sequence[Mapping[str, object]]) -> bool:
    if not locators:
        return False
    return all(
        row.get("type") == "pdf"
        and isinstance(row.get("page"), int)
        and not isinstance(row.get("page"), bool)
        and row["page"] > 0
        and not row.get("bbox")
        and _weak_quote(row.get("quote"))
        for row in locators
    )


def _weak_quote(value: object) -> bool:
    quote = str(value or "").strip()
    return not quote or quote.startswith("![")


_QUOTE_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^\)\n]*\)")
_QUOTE_LINK = re.compile(r"\[([^\]\n]*)\]\([^\)\n]*\)")
_QUOTE_HTML = re.compile(r"</?[a-zA-Z][^>\n]*>|<!--.*?-->")


def _clean_source_quote(value: str) -> str:
    value = _QUOTE_IMAGE.sub(" ", value)
    value = _QUOTE_LINK.sub(r"\1", value)
    value = _QUOTE_HTML.sub(" ", value)
    value = " ".join(html.unescape(value).split())
    return value[:300]


def _with_page_quotes(
    locators: Sequence[Mapping[str, object]], quotes: Mapping[int, str]
) -> tuple[Mapping[str, object], ...]:
    if not _scanned_pages_only(locators):
        return tuple(locators)
    result: list[Mapping[str, object]] = []
    for locator in locators:
        updated = dict(locator)
        page = locator.get("page")
        if (
            locator.get("type") == "pdf"
            and not locator.get("bbox")
            and _weak_quote(locator.get("quote"))
            and isinstance(page, int)
            and page in quotes
        ):
            updated["quote"] = quotes[page]
        result.append(updated)
    return tuple(result)
