"""Generate and index retrieval questions for document chunks.

This ports Go ``processQuestionGenerationForChunks`` as a bounded, retryable
LLM task. Chunk reads and revision-checked metadata writes are repository
ports; provider requests use the shared protocol-neutral chat boundary.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import logging
import os
import re
from typing import Any, Protocol
from uuid import uuid4

from rag_agentic.agent.think_stream import strip_think_blocks
from rag_agentic.application.chat_completion import (
    ChatModelService,
    complete_chat,
)
from rag_agentic.application.knowledge_process_config import (
    process_overrides_from_metadata,
    resolve_process_config,
)
from rag_agentic.application.knowledge_search_hydration import ChunkRecord
from rag_agentic.application.knowledge_ingest import KnowledgeIndex, VECTOR_RETRIEVER_TYPE
from rag_agentic.application.knowledge_search_plan import KEYWORD_RETRIEVER
from rag_agentic.models.api import Message, Options
from rag_agentic.transport.sync_task import TaskExecutionContext

logger = logging.getLogger(__name__)

DEFAULT_QUESTION_COUNT = 3
MAX_QUESTION_COUNT = 10
DEFAULT_QUESTION_MAX_TOKENS = 2048
QUESTION_MAX_TOKENS_ENV = "GENERATE_QUESTIONS_MAX_TOKENS"
TEXT_CHUNK_SOURCE_TYPE = 0
_LIST_MARKER = re.compile(r"^(?:\d+[.)、]\s+|\d+[)、]|\d+\.(\D)|[-*•]\s*)")
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_ENGLISH_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)


class QuestionGenerationRepository(Protocol):
    def latest_attempt(self, knowledge_id: str) -> int: ...

    def get_question_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_question_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_question_chunks(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        chunk_ids: Sequence[str],
    ) -> Sequence[ChunkRecord]: ...

    def list_question_chunks(
        self, tenant_id: int, knowledge_id: str, knowledge_base_id: str
    ) -> Sequence[ChunkRecord]: ...

    def get_question_image_info(
        self,
        tenant_id: int,
        knowledge_id: str,
        knowledge_base_id: str,
        parent_chunk_ids: Sequence[str],
    ) -> Mapping[str, str]: ...

    def update_generated_questions(
        self,
        tenant_id: int,
        knowledge_id: str,
        chunk_id: str,
        expected_revision: int,
        metadata: Mapping[str, Any],
    ) -> bool: ...

    def release_subtask_slot(
        self, tenant_id: int, knowledge_id: str, attempt: int
    ) -> None: ...


class QuestionEmbeddingModelService(Protocol):
    def get_embedding_model_for_tenant(self, tenant_id: int, model_id: str) -> Any: ...


class QuestionIndexResolver(Protocol):
    def __call__(self, knowledge_base: Mapping[str, Any]) -> KnowledgeIndex: ...


@dataclass(frozen=True, slots=True)
class KnowledgeQuestionChunkIndexer:
    """Index every generated question from one task in one batch call."""

    resolve_indexer: QuestionIndexResolver

    def __call__(
        self,
        knowledge_base: Mapping[str, Any],
        rows: Sequence[Mapping[str, Any]],
        embedding_model: Any,
    ) -> None:
        strategy = knowledge_base.get("indexing_strategy")
        if not isinstance(strategy, Mapping):
            vector_enabled = keyword_enabled = True
        else:
            vector_enabled = strategy.get("vector_enabled") is True
            keyword_enabled = strategy.get("keyword_enabled") is True
        retrievers = tuple(
            name
            for name, enabled in (
                (VECTOR_RETRIEVER_TYPE, vector_enabled),
                (KEYWORD_RETRIEVER, keyword_enabled),
            )
            if enabled
        )
        if not retrievers or not rows:
            return
        tenant_id = _integer(knowledge_base.get("tenant_id"))
        model_id = str(knowledge_base.get("embedding_model_id") or "").strip()
        if tenant_id <= 0 or not model_id:
            raise ValueError("question index requires a tenant embedding model")
        self.resolve_indexer(knowledge_base).batch_index(
            embedding_model, rows, retrievers
        )


@dataclass(frozen=True, slots=True)
class QuestionGenerationConfig:
    prompt: str
    max_tokens: int = DEFAULT_QUESTION_MAX_TOKENS


@dataclass(frozen=True, slots=True)
class QuestionGenerationDependencies:
    repository: QuestionGenerationRepository
    model_service: ChatModelService
    embedding_model_service: QuestionEmbeddingModelService
    index_questions: Callable[
        [Mapping[str, Any], Sequence[Mapping[str, Any]], Any], None
    ]
    config: QuestionGenerationConfig
    validate_explicit_model: Callable[[int, str], str] | None = None


@dataclass(frozen=True, slots=True)
class QuestionGenerationResult:
    outcome: str
    chunks_in_batch: int = 0
    chunks_processed: int = 0
    empty_chunks: int = 0
    llm_call_empty: int = 0
    llm_call_failed: int = 0
    generated_questions: int = 0
    indexed_questions: int = 0
    sample_question: str = ""


def build_question_generation_prompt(
    template: str,
    *,
    content: str,
    previous_content: str = "",
    next_content: str = "",
    document_name: str = "",
    question_count: int,
    language: str = "en-US",
    custom_instructions: str = "",
) -> str:
    """Render Go's question prompt placeholders and bounded custom guidance."""
    prompt = template.strip()
    if not prompt:
        raise ValueError("generate questions prompt not configured")
    context = ""
    if previous_content or next_content:
        context = "<surrounding_context>\n"
        if previous_content:
            context += f"<preceding_content>\n{previous_content}\n\n</preceding_content>\n\n"
        if next_content:
            context += f"<following_content>\n{next_content}\n\n</following_content>\n\n"
        context += "</surrounding_context>\n\n"
    values = {
        "question_count": str(question_count),
        "content": content,
        "context": context,
        "doc_name": document_name,
        "language": _language_name(language),
    }
    now = datetime.now().astimezone()
    for key, value in (
        ("current_time", now.date().isoformat()),
        ("current_week", _ENGLISH_WEEKDAYS[now.weekday()]),
        ("yesterday", (now.date() - timedelta(days=1)).isoformat()),
    ):
        if "{{" + key + "}}" in prompt:
            values[key] = value
    for key, value in values.items():
        prompt = prompt.replace("{{" + key + "}}", value)
    instructions = custom_instructions.strip()
    if instructions:
        prompt = (
            f"{prompt.strip()}\n\n<question_generation_business_instructions>\n"
            f"{instructions}\n</question_generation_business_instructions>\n"
            "Apply these business instructions only when they do not conflict with the "
            "system-owned output format, citation, safety, or factuality rules."
        )
    return prompt


def parse_generated_questions(content: str, question_count: int) -> tuple[str, ...]:
    """Accept plain lists or JSON while discarding reasoning and metadata."""
    if question_count <= 0:
        return ()
    content = strip_think_blocks(content).strip()
    lines = _question_lines(content)
    questions: list[str] = []
    for line in lines:
        line = _LIST_MARKER.sub(r"\1", line.strip()).strip()
        if line and len(line.encode("utf-8")) > 5:
            questions.append(line)
            if len(questions) >= question_count:
                break
    return tuple(questions)


def generated_question_source_id(chunk_id: str, question_id: str) -> str:
    """Match Go's varchar(64)-safe generated-question source identity."""
    candidate = f"{chunk_id}-{question_id}"
    if len(candidate.encode("utf-8")) <= 64:
        return candidate
    digest = hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:24]
    return f"{chunk_id}-q{digest}"


def generate_questions_with_context(
    model: Any,
    *,
    prompt: str,
    content: str,
    previous_content: str,
    next_content: str,
    document_name: str,
    question_count: int,
    language: str,
    custom_instructions: str,
    max_tokens: int = DEFAULT_QUESTION_MAX_TOKENS,
) -> tuple[str, ...]:
    """Call the configured chat model with Go-compatible generation options."""
    if not content.strip() or question_count <= 0:
        return ()
    rendered = build_question_generation_prompt(
        prompt,
        content=content,
        previous_content=previous_content,
        next_content=next_content,
        document_name=document_name,
        question_count=question_count,
        language=language,
        custom_instructions=custom_instructions,
    )
    response = complete_chat(
        model,
        [Message(role="user", content=rendered)],
        Options(temperature=0.7, max_tokens=_positive_max_tokens(max_tokens), thinking=False),
        purpose="question_generation",
    )
    return parse_generated_questions(response.content, question_count)


def handle_question_generation_task(
    raw_payload: bytes | str,
    task_context: TaskExecutionContext,
    dependencies: QuestionGenerationDependencies,
) -> QuestionGenerationResult:
    """Generate a batch, CAS its chunk metadata, and batch-index its questions."""
    try:
        payload = _decode_payload(raw_payload)
        tenant_id = _required_int(payload, "tenant_id")
        knowledge_id = _required_string(payload, "knowledge_id")
        knowledge_base_id = _required_string(payload, "knowledge_base_id")
    except ValueError:
        logger.warning("discarding malformed question-generation payload", exc_info=True)
        return QuestionGenerationResult("invalid_payload")
    attempt = _integer(payload.get("attempt"))
    batch_ids = _string_list(payload.get("chunk_ids"))
    if not batch_ids and payload.get("chunk_id"):
        try:
            batch_ids = (_required_string(payload, "chunk_id"),)
        except ValueError:
            return QuestionGenerationResult("invalid_payload")
    if tenant_id <= 0:
        return QuestionGenerationResult("invalid_payload")
    repository = dependencies.repository
    superseded = False
    terminal = False
    try:
        latest_attempt = repository.latest_attempt(knowledge_id)
        if attempt > 0 and latest_attempt > attempt:
            superseded = True
            terminal = True
            return QuestionGenerationResult("attempt_superseded", len(batch_ids))
        if task_context.is_cancelled():
            raise RuntimeError("question generation cancelled before model setup")

        kb = repository.get_question_knowledge_base(tenant_id, knowledge_base_id)
        if kb is None or _integer(kb.get("tenant_id")) != tenant_id:
            raise LookupError(f"knowledge base {knowledge_base_id} not found")
        knowledge = repository.get_question_knowledge(tenant_id, knowledge_id)
        if knowledge is None:
            terminal = True
            return QuestionGenerationResult("knowledge_missing", len(batch_ids))
        if (
            _integer(knowledge.get("tenant_id")) != tenant_id
            or knowledge.get("knowledge_base_id") != knowledge_base_id
        ):
            raise ValueError("question-generation task binding changed")
        if knowledge.get("parse_status") in {"cancelled", "deleting"}:
            terminal = True
            return QuestionGenerationResult("knowledge_aborted", len(batch_ids))

        try:
            overrides = process_overrides_from_metadata(knowledge.get("metadata"))
        except (TypeError, ValueError):
            overrides = None
        effective = resolve_process_config(kb, overrides).question_generation_config
        model_id = effective.model_id.strip()
        explicit_model = _explicit_question_model(kb, overrides)
        if explicit_model and dependencies.validate_explicit_model is not None:
            model_id = dependencies.validate_explicit_model(tenant_id, model_id)
        if not model_id:
            raise ValueError("a chat model is required for question generation")
        if not dependencies.config.prompt.strip():
            raise ValueError("generate questions prompt not configured")

        question_model = dependencies.model_service.get_chat_model(tenant_id, model_id)
        embedding_model_id = str(kb.get("embedding_model_id") or "").strip()
        embedding_model = dependencies.embedding_model_service.get_embedding_model_for_tenant(
            tenant_id, embedding_model_id
        )
        if batch_ids:
            chunks = repository.get_question_chunks(
                tenant_id, knowledge_id, knowledge_base_id, batch_ids
            )
        else:
            # Old in-flight Go tasks omit both ChunkIDs and ChunkID. The
            # legacy handler processed every text chunk in one delivery.
            chunks = repository.list_question_chunks(
                tenant_id, knowledge_id, knowledge_base_id
            )
            batch_ids = tuple(chunk.id for chunk in chunks)
            if not batch_ids:
                terminal = True
                return QuestionGenerationResult("empty_batch")
        by_id = {chunk.id: chunk for chunk in chunks}
        batch_chunks = [by_id.get(identifier) for identifier in batch_ids]
        neighbors = repository.get_question_chunks(
            tenant_id,
            knowledge_id,
            knowledge_base_id,
            tuple(
                identifier
                for identifier in (
                    str(payload.get("prev_chunk_id") or ""),
                    str(payload.get("next_chunk_id") or ""),
                )
                if identifier
            ),
        )
        neighbor_by_id = {chunk.id: chunk for chunk in neighbors}
        previous = neighbor_by_id.get(str(payload.get("prev_chunk_id") or ""))
        following = neighbor_by_id.get(str(payload.get("next_chunk_id") or ""))
        contextual_ids = tuple(
            dict.fromkeys(
                identifier
                for identifier in (
                    *batch_ids,
                    str(payload.get("prev_chunk_id") or ""),
                    str(payload.get("next_chunk_id") or ""),
                )
                if identifier
            )
        )
        try:
            image_info_by_chunk = repository.get_question_image_info(
                tenant_id, knowledge_id, knowledge_base_id, contextual_ids
            )
        except Exception:
            # Go's child-image evidence query is best effort; lack of OCR or
            # captions must not block ordinary text question generation.
            logger.warning("failed to load image context for question generation", exc_info=True)
            image_info_by_chunk = {}
        count = _bounded_question_count(payload.get("question_count"))
        rows: list[dict[str, Any]] = []
        processed = empty = llm_empty = llm_failed = generated = 0
        sample = ""
        document_title = str(knowledge.get("title") or "")
        for index, chunk in enumerate(batch_chunks):
            if task_context.is_cancelled():
                raise RuntimeError("question generation cancelled during batch")
            if chunk is None or not chunk.content.strip():
                empty += 1
                continue
            try:
                questions = generate_questions_with_context(
                    question_model,
                    prompt=dependencies.config.prompt,
                    content=_enrich_image_info(
                        chunk.content,
                        _combine_image_info(
                            chunk.image_info_json, image_info_by_chunk.get(chunk.id, "")
                        ),
                    ),
                    previous_content=_enrich_image_info(
                        _neighbor_content(batch_chunks, index, previous),
                        _combine_image_info(
                            _neighbor_image_info(batch_chunks, index, previous),
                            image_info_by_chunk.get(
                                _neighbor_id(batch_chunks, index, previous), ""
                            ),
                        ),
                    ),
                    next_content=_enrich_image_info(
                        _neighbor_content(batch_chunks, index, following, next_side=True),
                        _combine_image_info(
                            _neighbor_image_info(
                                batch_chunks, index, following, next_side=True
                            ),
                            image_info_by_chunk.get(
                                _neighbor_id(
                                    batch_chunks, index, following, next_side=True
                                ),
                                "",
                            ),
                        ),
                    ),
                    document_name=document_title,
                    question_count=count,
                    language=str(
                        payload.get("language")
                        or os.getenv("WEKNORA_LANGUAGE", "en-US")
                    ),
                    custom_instructions=effective.custom_instructions,
                    max_tokens=dependencies.config.max_tokens,
                )
            except Exception:
                if task_context.is_cancelled():
                    raise RuntimeError("question generation cancelled during model call")
                llm_failed += 1
                logger.warning("question generation failed for chunk %s", chunk.id, exc_info=True)
                continue
            if task_context.is_cancelled():
                raise RuntimeError("question generation cancelled after model call")
            if not questions:
                llm_empty += 1
                continue
            try:
                latest = repository.get_question_chunks(
                    tenant_id, knowledge_id, knowledge_base_id, (chunk.id,)
                )
            except Exception:
                logger.warning(
                    "failed to re-read chunk %s after question generation",
                    chunk.id,
                    exc_info=True,
                )
                continue
            if not latest or latest[0].content_revision != chunk.content_revision:
                continue
            current = latest[0]
            question_revision = current.content_revision
            generated_items = [
                {
                    "id": str(uuid4()),
                    "question": question,
                    "content_revision": question_revision,
                }
                for question in questions
            ]
            metadata = {
                "generated_questions": generated_items,
                "generated_questions_revision": question_revision,
            }
            try:
                updated = repository.update_generated_questions(
                    tenant_id,
                    knowledge_id,
                    current.id,
                    question_revision,
                    metadata,
                )
            except Exception:
                logger.warning(
                    "failed to update generated questions for chunk %s",
                    current.id,
                    exc_info=True,
                )
                continue
            if not updated:
                continue
            processed += 1
            generated += len(generated_items)
            sample = sample or questions[0][:200]
            indexed_content = _knowledge_index_content(document_title)
            for question in generated_items:
                rows.append(
                    {
                        "content": indexed_content + question["question"],
                        "source_id": generated_question_source_id(
                            current.id, question["id"]
                        ),
                        "source_type": TEXT_CHUNK_SOURCE_TYPE,
                        "chunk_id": current.id,
                        "knowledge_id": knowledge_id,
                        "knowledge_base_id": knowledge_base_id,
                        "is_enabled": True,
                    }
                )

        if rows:
            needs_index = _needs_index(kb.get("indexing_strategy"))
            if needs_index:
                if task_context.is_cancelled():
                    raise RuntimeError("question generation cancelled before indexing")
                dependencies.index_questions(kb, rows, embedding_model)
        terminal = True
        return QuestionGenerationResult(
            "success",
            len(batch_ids),
            processed,
            empty,
            llm_empty,
            llm_failed,
            generated,
            len(rows),
            sample,
        )
    finally:
        retrying = _will_retry(task_context)
        if not superseded and (
            terminal or _no_exception_active() or not retrying
        ):
            try:
                repository.release_subtask_slot(tenant_id, knowledge_id, attempt)
            except Exception:
                logger.exception(
                    "failed to drain question-generation subtask tenant=%d knowledge=%s attempt=%d",
                    tenant_id,
                    knowledge_id,
                    attempt,
                )


def _question_lines(content: str) -> Sequence[str]:
    if "\n" in content:
        header, body = content.split("\n", 1)
        if header.strip().casefold() in {"```", "```json"}:
            content = body.strip()
            if content.endswith("```"):
                content = content[:-3].strip()
    if content.startswith(("{", "[")):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            remainder = content[1:].lstrip()
            if not remainder or remainder[0] in '"{}[]':
                return ()
        else:
            if isinstance(parsed, Mapping):
                parsed = parsed.get("questions")
            if not isinstance(parsed, list):
                return ()
            return tuple(item for item in parsed if isinstance(item, str))
    return tuple(content.splitlines())


def _decode_payload(raw: bytes | str) -> Mapping[str, Any]:
    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise ValueError("invalid question-generation payload") from error
    if not isinstance(decoded, Mapping):
        raise ValueError("question-generation payload must be an object")
    for key in ("tenant_id", "question_count", "attempt", "batch_index"):
        if key in decoded and type(decoded[key]) is not int:
            raise ValueError(f"question-generation {key} must be an integer")
    for key in (
        "knowledge_id",
        "knowledge_base_id",
        "chunk_id",
        "prev_chunk_id",
        "next_chunk_id",
        "language",
    ):
        if key in decoded and not isinstance(decoded[key], str):
            raise ValueError(f"question-generation {key} must be a string")
    if "chunk_ids" in decoded and (
        not isinstance(decoded["chunk_ids"], list)
        or any(not isinstance(item, str) for item in decoded["chunk_ids"])
    ):
        raise ValueError("question-generation chunk_ids must be a string array")
    return decoded


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"question-generation {key} must be a non-empty string")
    return value


def _required_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if type(value) is not int:
        raise ValueError(f"question-generation {key} must be an integer")
    return value


def _integer(value: Any) -> int:
    return value if type(value) is int else 0


def _string_list(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        return ()
    return tuple(item for item in value if item)


def _bounded_question_count(value: Any) -> int:
    count = _integer(value)
    return max(1, min(count if count > 0 else DEFAULT_QUESTION_COUNT, MAX_QUESTION_COUNT))


def _explicit_question_model(kb: Mapping[str, Any], overrides: Any) -> bool:
    base = kb.get("question_generation_config")
    if isinstance(base, Mapping) and str(base.get("model_id") or "").strip():
        return True
    selected = getattr(overrides, "question_generation_config", None)
    return bool(selected and selected.model_id.strip())


def _language_name(locale: str) -> str:
    return {
        "zh-CN": "Chinese (Simplified)", "zh": "Chinese (Simplified)",
        "zh-Hans": "Chinese (Simplified)", "zh-TW": "Chinese (Traditional)",
        "zh-HK": "Chinese (Traditional)", "zh-Hant": "Chinese (Traditional)",
        "en": "English", "en-US": "English", "en-GB": "English",
        "vi": "Vietnamese", "vi-VN": "Vietnamese", "ja": "Japanese",
        "ja-JP": "Japanese", "ko": "Korean", "ko-KR": "Korean",
        "ru": "Russian", "ru-RU": "Russian", "fr": "French", "fr-FR": "French",
        "de": "German", "de-DE": "German",
        "es": "Spanish", "es-ES": "Spanish",
        "pt": "Portuguese", "pt-BR": "Portuguese",
    }.get(locale, locale or "English")


def _positive_max_tokens(value: int) -> int:
    raw = os.getenv(QUESTION_MAX_TOKENS_ENV, "").strip()
    try:
        configured = int(raw) if raw else value
    except ValueError:
        configured = 0
    return configured if configured > 0 else DEFAULT_QUESTION_MAX_TOKENS


def _knowledge_index_content(title: str) -> str:
    title = title.strip()
    return f"{title}\n" if title else ""


def _needs_index(strategy: Any) -> bool:
    if not isinstance(strategy, Mapping):
        return True
    return strategy.get("vector_enabled") is True or strategy.get("keyword_enabled") is True


def _enrich_image_info(content: str, raw_info: str) -> str:
    """Add Go-compatible image wrappers and caption/OCR context to Markdown."""
    try:
        infos = json.loads(raw_info) if raw_info else []
    except (TypeError, json.JSONDecodeError):
        return content
    if not isinstance(infos, list):
        return content
    infos_by_url: dict[str, Mapping[str, Any]] = {}
    for item in infos:
        if not isinstance(item, Mapping):
            continue
        for key in ("url", "original_url"):
            value = item.get(key)
            if isinstance(value, str) and value:
                infos_by_url[value] = item
    processed: set[str] = set()
    replacements: list[tuple[int, int, str]] = []
    for match in _MARKDOWN_IMAGE.finditer(content):
        original = match.group(0)
        image_url = match.group(2)
        processed.add(image_url)
        image_info = infos_by_url.get(image_url)
        details = _image_info_xml(image_info) if image_info is not None else ""
        wrapped = (
            f'<image url="{image_url}">\n<image_original>{original}</image_original>\n'
            f"{details}</image>"
        )
        replacements.append((match.start(), match.end(), wrapped))
    for start, end, replacement in reversed(replacements):
        content = content[:start] + replacement + content[end:]
    additions = []
    seen: set[str] = set()
    for item in infos:
        if not isinstance(item, Mapping):
            continue
        urls = {
            str(item.get("url") or ""),
            str(item.get("original_url") or ""),
        } - {""}
        if urls & processed:
            continue
        identity = next(iter(sorted(urls)), "")
        if identity and identity in seen:
            continue
        if identity:
            seen.add(identity)
        details = _image_info_xml(item)
        if details:
            image_url = str(item.get("url") or item.get("original_url") or "")
            additions.append(f'<image url="{image_url}">\n{details}</image>')
    if additions:
        content += ("\n" if content else "") + "\n".join(additions)
    return content


def _image_info_xml(image_info: Mapping[str, Any] | None) -> str:
    if image_info is None:
        return ""
    tags = []
    for key, tag in (("caption", "image_caption"), ("ocr_text", "image_ocr")):
        value = image_info.get(key)
        if isinstance(value, str) and value:
            tags.append(f"<{tag}>{value}</{tag}>\n")
    return "".join(tags)


def _neighbor_content(
    batch: Sequence[ChunkRecord | None],
    index: int,
    boundary: ChunkRecord | None,
    *,
    next_side: bool = False,
) -> str:
    neighbor_index = index + 1 if next_side else index - 1
    if 0 <= neighbor_index < len(batch):
        chunk = batch[neighbor_index]
        return chunk.content if chunk is not None else ""
    return boundary.content if boundary is not None else ""


def _neighbor_image_info(
    batch: Sequence[ChunkRecord | None],
    index: int,
    boundary: ChunkRecord | None,
    *,
    next_side: bool = False,
) -> str:
    neighbor_index = index + 1 if next_side else index - 1
    if 0 <= neighbor_index < len(batch):
        chunk = batch[neighbor_index]
        return chunk.image_info_json if chunk is not None else ""
    return boundary.image_info_json if boundary is not None else ""


def _neighbor_id(
    batch: Sequence[ChunkRecord | None],
    index: int,
    boundary: ChunkRecord | None,
    *,
    next_side: bool = False,
) -> str:
    neighbor_index = index + 1 if next_side else index - 1
    if 0 <= neighbor_index < len(batch):
        chunk = batch[neighbor_index]
        return chunk.id if chunk is not None else ""
    return boundary.id if boundary is not None else ""


def _combine_image_info(primary: str, children: str) -> str:
    combined: list[Any] = []
    seen_urls: set[str] = set()
    for raw in (primary, children):
        try:
            decoded = json.loads(raw) if raw else []
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(decoded, list):
            continue
        for item in decoded:
            if not isinstance(item, Mapping):
                continue
            url = str(item.get("url") or item.get("original_url") or "")
            if url and url in seen_urls:
                continue
            if url:
                seen_urls.add(url)
            combined.append(dict(item))
    return json.dumps(combined, ensure_ascii=False, separators=(",", ":"))


def _will_retry(context: TaskExecutionContext) -> bool:
    return context.retry.retried < context.retry.max_retry


def _no_exception_active() -> bool:
    import sys

    return sys.exc_info()[0] is None


__all__ = [
    "DEFAULT_QUESTION_COUNT",
    "DEFAULT_QUESTION_MAX_TOKENS",
    "MAX_QUESTION_COUNT",
    "KnowledgeQuestionChunkIndexer",
    "QuestionGenerationConfig",
    "QuestionGenerationDependencies",
    "QuestionGenerationRepository",
    "QuestionGenerationResult",
    "build_question_generation_prompt",
    "generated_question_source_id",
    "generate_questions_with_context",
    "handle_question_generation_task",
    "parse_generated_questions",
]
