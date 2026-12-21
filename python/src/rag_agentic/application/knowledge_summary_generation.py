"""Run the asynchronous document summary workflow."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import json
import logging
import sys
from typing import Any, Protocol

from rag_agentic.application.chat_completion import ChatModelService, complete_chat
from rag_agentic.application.document_summary import (
    DEFAULT_SUMMARY_MAX_INPUT_CHARS,
    DEFAULT_SUMMARY_MAX_TOKENS,
    SUMMARY_FALLBACK_MAX_RUNES,
    DocumentSummary,
    InsufficientSummaryContentError,
    KnowledgeProfile,
    build_summary_chunk_content,
    enrich_summary_images,
    parse_document_summary_output,
    prepare_summary_input,
    reconstruct_summary_content,
    validate_summary_response,
)
from rag_agentic.application.structured_output import response_format_unsupported
from rag_agentic.application.knowledge_ingest import (
    VECTOR_RETRIEVER_TYPE,
    KnowledgeIndex,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_search_plan import KEYWORD_RETRIEVER
from rag_agentic.models.api import Message, Options
from rag_agentic.transport.sync_task import TaskExecutionContext

logger = logging.getLogger(__name__)

SUMMARY_STATUS_PENDING = "pending"
SUMMARY_STATUS_PROCESSING = "processing"
SUMMARY_STATUS_COMPLETED = "completed"
SUMMARY_STATUS_FAILED = "failed"
PARSE_ABORTED = frozenset({"cancelled", "deleting"})
SUMMARY_CHUNK_TYPES = ("text", "image_ocr", "image_caption", "image_vector")
_SUMMARY_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "gist": {"type": "string"},
        "topics": {"type": "array", "items": {"type": "string"}},
        "doc_type": {"type": "string"},
        "typical_question": {"type": "string"},
    },
    "required": ["summary", "gist", "topics", "doc_type", "typical_question"],
    "additionalProperties": False,
}


class SummaryRepository(Protocol):
    def get_summary_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_summary_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None: ...

    def list_chunks_by_knowledge_id_and_types(
        self, tenant_id: int, knowledge_id: str, chunk_types: Sequence[str]
    ) -> Sequence[ChunkRecord | None]: ...

    def update_summary(
        self,
        tenant_id: int,
        knowledge_id: str,
        *,
        description: str,
        profile: Mapping[str, Any] | None,
        status: str,
    ) -> bool: ...

    def summary_source_is_current(
        self,
        tenant_id: int,
        knowledge_id: str,
        custom_metadata: Any,
        chunks: Sequence[ChunkRecord],
    ) -> bool: ...

    def upsert_summary_chunk(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        parent_chunk_id: str,
        content: str,
    ) -> Mapping[str, Any]: ...

    def latest_attempt(self, knowledge_id: str) -> int: ...

    def update_summary_status(
        self, tenant_id: int, knowledge_id: str, status: str
    ) -> None: ...

    def release_subtask_slot(
        self, tenant_id: int, knowledge_id: str, attempt: int
    ) -> None: ...


SummaryChunkIndexer = Callable[[Mapping[str, Any], Mapping[str, Any]], None]
SummaryIndexResolver = Callable[[Mapping[str, Any]], KnowledgeIndex]
SummaryProfileRefreshRequester = Callable[
    [Mapping[str, Any], str, Mapping[str, Any]], None
]


class SummaryEmbeddingModelService(Protocol):
    def get_embedding_model_for_tenant(self, tenant_id: int, model_id: str) -> Any: ...


class KnowledgeSummaryChunkIndexer:
    """Adapt one persisted summary chunk to the shared knowledge index port."""

    def __init__(
        self,
        model_service: SummaryEmbeddingModelService,
        resolve_indexer: SummaryIndexResolver,
    ) -> None:
        self._model_service = model_service
        self._resolve_indexer = resolve_indexer

    def __call__(
        self, knowledge_base: Mapping[str, Any], chunk: Mapping[str, Any]
    ) -> None:
        tenant_id = _integer(knowledge_base.get("tenant_id"))
        strategy = _mapping(knowledge_base.get("indexing_strategy"))
        if strategy is None:
            vector_enabled = keyword_enabled = True
        else:
            vector_enabled = strategy.get("vector_enabled") is True
            keyword_enabled = strategy.get("keyword_enabled") is True
        retriever_types = tuple(
            name
            for name, enabled in (
                (VECTOR_RETRIEVER_TYPE, vector_enabled),
                (KEYWORD_RETRIEVER, keyword_enabled),
            )
            if enabled
        )
        if not retriever_types:
            return
        model_id = str(knowledge_base.get("embedding_model_id") or "")
        if tenant_id <= 0 or not model_id:
            raise ValueError("summary index requires a tenant embedding model")
        indexer = self._resolve_indexer(knowledge_base)
        model = self._model_service.get_embedding_model_for_tenant(tenant_id, model_id)
        row = {
            "content": str(chunk.get("content") or ""),
            "source_id": str(chunk.get("id") or ""),
            "source_type": 0,
            "chunk_id": str(chunk.get("id") or ""),
            "knowledge_id": str(chunk.get("knowledge_id") or ""),
            "knowledge_base_id": str(chunk.get("knowledge_base_id") or ""),
            "tag_id": "",
            "is_enabled": chunk.get("is_enabled") is True,
        }
        indexer.batch_index(model, (row,), retriever_types)


@dataclass(frozen=True, slots=True)
class SummaryGenerationConfig:
    prompt: str
    max_input_chars: int = DEFAULT_SUMMARY_MAX_INPUT_CHARS
    max_completion_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS
    min_text_runes: int = 10
    output_format: str = ""

    @classmethod
    def from_prompt_template(
        cls,
        template: Mapping[str, Any],
        *,
        max_input_chars: int = DEFAULT_SUMMARY_MAX_INPUT_CHARS,
        max_completion_tokens: int = DEFAULT_SUMMARY_MAX_TOKENS,
        min_text_runes: int = 10,
    ) -> SummaryGenerationConfig:
        """Resolve the template content and its declared output contract."""
        prompt = template.get("content")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("summary prompt template content is required")
        output_format = template.get("output_format")
        return cls(
            prompt=prompt,
            max_input_chars=max_input_chars,
            max_completion_tokens=max_completion_tokens,
            min_text_runes=min_text_runes,
            output_format=output_format if isinstance(output_format, str) else "",
        )


@dataclass(frozen=True, slots=True)
class SummaryGenerationDependencies:
    repository: SummaryRepository
    model_service: ChatModelService
    config: SummaryGenerationConfig
    index_summary_chunk: SummaryChunkIndexer | None = None
    request_knowledge_base_profile_refresh: SummaryProfileRefreshRequester | None = None


@dataclass(frozen=True, slots=True)
class SummaryGenerationResult:
    outcome: str
    summary: DocumentSummary | None = None
    summary_chunk: Mapping[str, Any] | None = None
    retries_remaining: bool = False


def handle_summary_generation_task(
    raw_payload: bytes | str,
    task_context: TaskExecutionContext,
    dependencies: SummaryGenerationDependencies,
) -> SummaryGenerationResult:
    """Generate, validate, freshness-check and persist one document summary."""
    try:
        payload = _decode_payload(raw_payload)
    except ValueError:
        # Go drops malformed summary deliveries instead of burning retries.
        logger.warning("discarding malformed summary-generation payload", exc_info=True)
        return SummaryGenerationResult("invalid_payload")

    tenant_id = _required_int(payload, "tenant_id")
    knowledge_id = _required_string(payload, "knowledge_id")
    knowledge_base_id = _required_string(payload, "knowledge_base_id")
    attempt = _integer(payload.get("attempt"))
    refresh = payload.get("refresh") is True
    if tenant_id <= 0:
        raise ValueError("summary tenant_id must be positive")

    repository = dependencies.repository
    latest_attempt = repository.latest_attempt(knowledge_id)
    if attempt > 0 and latest_attempt > attempt:
        return SummaryGenerationResult("attempt_superseded")

    terminal = False
    metadata_snapshot: Any = None
    source_chunks: tuple[ChunkRecord, ...] = ()
    knowledge_base_for_profile: Mapping[str, Any] | None = None
    try:
        kb = repository.get_summary_knowledge_base(tenant_id, knowledge_base_id)
        if kb is None or kb.get("tenant_id") != tenant_id:
            raise LookupError(f"knowledge base {knowledge_base_id} not found")
        knowledge_base_for_profile = kb
        knowledge = repository.get_summary_knowledge(tenant_id, knowledge_id)
        if knowledge is None:
            return SummaryGenerationResult("knowledge_missing")
        if (
            knowledge.get("knowledge_base_id") != knowledge_base_id
            or knowledge.get("tenant_id") != tenant_id
        ):
            raise ValueError("summary task knowledge binding changed")
        if knowledge.get("parse_status") in PARSE_ABORTED:
            return SummaryGenerationResult("knowledge_aborted")
        model_id = str(kb.get("summary_model_id") or "")
        if not model_id:
            repository.update_summary_status(
                tenant_id, knowledge_id, SUMMARY_STATUS_FAILED
            )
            return SummaryGenerationResult("no_summary_model")

        repository.update_summary(
            tenant_id,
            knowledge_id,
            description=str(knowledge.get("description") or ""),
            profile=_profile_mapping(knowledge.get("profile")),
            status=SUMMARY_STATUS_PROCESSING,
        )
        all_chunks = repository.list_chunks_by_knowledge_id_and_types(
            tenant_id, knowledge_id, SUMMARY_CHUNK_TYPES
        )
        if any(
            chunk is None
            or chunk.tenant_id != tenant_id
            or chunk.knowledge_id != knowledge_id
            or chunk.knowledge_base_id != knowledge_base_id
            for chunk in all_chunks
        ):
            raise ValueError("summary task chunk binding changed")
        source_chunks = tuple(
            sorted(
                (
                    chunk
                    for chunk in all_chunks
                    if chunk is not None and chunk.chunk_type == "text"
                ),
                key=lambda chunk: (chunk.chunk_index, chunk.id),
            )
        )
        if not source_chunks:
            _save_state(
                repository, tenant_id, knowledge_id, "", None, SUMMARY_STATUS_FAILED
            )
            return SummaryGenerationResult("no_text_chunks")

        metadata_snapshot = knowledge.get("custom_metadata")
        content = reconstruct_summary_content(source_chunks)
        content = enrich_summary_images(
            content, tuple(chunk for chunk in all_chunks if chunk is not None)
        )
        try:
            user_content = prepare_summary_input(
                content,
                metadata_snapshot,
                max_input_chars=dependencies.config.max_input_chars,
                min_text_runes=dependencies.config.min_text_runes,
            )
        except InsufficientSummaryContentError:
            _save_state(
                repository, tenant_id, knowledge_id, "", None, SUMMARY_STATUS_FAILED
            )
            return SummaryGenerationResult("insufficient_content")

        language = _language_name(str(payload.get("language") or "en-US"))
        prompt = dependencies.config.prompt.replace("{{language}}", language)
        model = dependencies.model_service.get_chat_model(tenant_id, model_id)
        messages = [
            Message(role="system", content=prompt),
            Message(role="user", content=user_content),
        ]
        options = Options(
            temperature=0.3,
            max_tokens=(
                dependencies.config.max_completion_tokens
                if dependencies.config.max_completion_tokens > 0
                else DEFAULT_SUMMARY_MAX_TOKENS
            ),
            thinking=False,
            format=(
                _SUMMARY_JSON_SCHEMA
                if dependencies.config.output_format.casefold() == "json"
                else None
            ),
        )
        try:
            response = complete_chat(
                model, messages, options, purpose="document_summary"
            )
        except Exception as error:
            if (
                options.format is None
                or task_context.cancellation_event.is_set()
                or not response_format_unsupported(error)
            ):
                raise
            response = complete_chat(
                model,
                messages,
                replace(options, format=None),
                purpose="document_summary",
            )
        summary = parse_document_summary_output(validate_summary_response(response))

        if not repository.summary_source_is_current(
            tenant_id, knowledge_id, metadata_snapshot, source_chunks
        ):
            return SummaryGenerationResult("content_revision_changed")

        _save_state(
            repository,
            tenant_id,
            knowledge_id,
            summary.summary,
            _profile_to_mapping(summary.profile),
            SUMMARY_STATUS_COMPLETED,
        )
        summary_chunk = None
        if summary.summary.strip() and _needs_vector_index(kb.get("indexing_strategy")):
            summary_chunk = repository.upsert_summary_chunk(
                tenant_id,
                knowledge_id,
                knowledge_base_id,
                source_chunks[0].id,
                build_summary_chunk_content(summary.summary, summary.profile),
            )
            if dependencies.index_summary_chunk is None:
                raise RuntimeError("summary vector index adapter is not configured")
            dependencies.index_summary_chunk(kb, summary_chunk)
        terminal = True
        return SummaryGenerationResult("completed", summary, summary_chunk)
    except Exception:
        retrying = _will_retry(task_context)
        if retrying:
            # Keep a previously generated description visible during retries.
            current = repository.get_summary_knowledge(tenant_id, knowledge_id)
            if current is not None:
                _save_state(
                    repository,
                    tenant_id,
                    knowledge_id,
                    str(current.get("description") or ""),
                    _profile_mapping(current.get("profile")),
                    SUMMARY_STATUS_PENDING,
                )
        else:
            current = repository.get_summary_knowledge(tenant_id, knowledge_id)
            if current is not None:
                if source_chunks and not repository.summary_source_is_current(
                    tenant_id, knowledge_id, metadata_snapshot, source_chunks
                ):
                    terminal = True
                    return SummaryGenerationResult("content_revision_changed")
                if source_chunks:
                    fallback = _first_chunk_fallback(source_chunks)
                    _save_state(
                        repository,
                        tenant_id,
                        knowledge_id,
                        fallback,
                        None,
                        SUMMARY_STATUS_FAILED,
                    )
                else:
                    repository.update_summary_status(
                        tenant_id, knowledge_id, SUMMARY_STATUS_FAILED
                    )
        if not retrying:
            terminal = True
        raise
    finally:
        if (
            knowledge_base_for_profile is not None
            and dependencies.request_knowledge_base_profile_refresh is not None
            and sys.exc_info()[0] is None
        ):
            try:
                trace_fields = {
                    key: payload[key]
                    for key in (
                        "lf_trace_id",
                        "lf_parent_obs_id",
                        "lf_traceparent",
                        "lf_user_id",
                        "lf_session_id",
                    )
                    if key in payload
                }
                dependencies.request_knowledge_base_profile_refresh(
                    knowledge_base_for_profile,
                    str(payload.get("language") or "en-US"),
                    trace_fields,
                )
            except Exception:
                logger.warning(
                    "failed to request knowledge-base profile refresh for %s",
                    knowledge_base_id,
                    exc_info=True,
                )
        if not refresh and (
            terminal or sys.exc_info()[0] is None or not _will_retry(task_context)
        ):
            try:
                repository.release_subtask_slot(tenant_id, knowledge_id, attempt)
            except Exception:
                logger.exception(
                    "failed to drain summary subtask slot tenant=%d knowledge=%s attempt=%d",
                    tenant_id,
                    knowledge_id,
                    attempt,
                )


def _save_state(
    repository: SummaryRepository,
    tenant_id: int,
    knowledge_id: str,
    description: str,
    profile: Mapping[str, Any] | None,
    status: str,
) -> None:
    if not repository.update_summary(
        tenant_id,
        knowledge_id,
        description=description,
        profile=profile,
        status=status,
    ):
        raise LookupError(f"knowledge {knowledge_id} disappeared during summary update")


def _decode_payload(raw: bytes | str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError("invalid summary-generation payload") from error
    if not isinstance(value, Mapping):
        raise ValueError("summary-generation payload must be an object")
    return dict(value)


def _required_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int:
        raise ValueError(f"summary payload field {key!r} must be an integer")
    return value


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"summary payload field {key!r} must be a non-empty string")
    return value


def _integer(value: object) -> int:
    return value if type(value) is int else 0


def _will_retry(context: TaskExecutionContext) -> bool:
    return context.retry.retried < context.retry.max_retry


def _first_chunk_fallback(chunks: Sequence[ChunkRecord]) -> str:
    if not chunks:
        return ""
    return chunks[0].content.strip()[:SUMMARY_FALLBACK_MAX_RUNES]


def _profile_mapping(raw: object) -> Mapping[str, Any] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, bytes | str):
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        return value if isinstance(value, Mapping) else None
    return None


def _mapping(raw: object) -> Mapping[str, Any] | None:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, bytes | str):
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return None
        return value if isinstance(value, Mapping) else None
    return None


def _profile_to_mapping(profile: KnowledgeProfile | None) -> Mapping[str, Any] | None:
    if profile is None:
        return None
    return {
        "gist": profile.gist,
        "topics": list(profile.topics),
        "doc_type": profile.doc_type,
        "typical_question": profile.typical_question,
    }


def _needs_vector_index(raw: object) -> bool:
    strategy = _profile_mapping(raw)
    if strategy is None:
        return True
    return (
        strategy.get("vector_enabled") is True
        or strategy.get("keyword_enabled") is True
    )


def _language_name(locale: str) -> str:
    return {
        "zh-CN": "Chinese (Simplified)",
        "zh": "Chinese (Simplified)",
        "zh-TW": "Chinese (Traditional)",
        "en": "English",
        "en-US": "English",
        "en-GB": "English",
        "vi": "Vietnamese",
        "vi-VN": "Vietnamese",
        "ja": "Japanese",
        "ja-JP": "Japanese",
        "ko": "Korean",
        "ko-KR": "Korean",
    }.get(locale, locale)


__all__ = [
    "KnowledgeSummaryChunkIndexer",
    "SummaryGenerationConfig",
    "SummaryGenerationDependencies",
    "SummaryGenerationResult",
    "SummaryEmbeddingModelService",
    "SummaryIndexResolver",
    "handle_summary_generation_task",
]
