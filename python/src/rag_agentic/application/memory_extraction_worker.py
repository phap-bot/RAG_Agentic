"""Run lease-protected transcript extraction and persist per-segment progress."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import logging
from threading import Event
from typing import Callable, Mapping, Protocol, Sequence
import uuid

from rag_agentic.application.memory_extraction import (
    EXTRACT_CONTEXT_LINES,
    EXTRACT_MAX_LINE_RUNES,
    EXTRACT_MAX_MESSAGES_PER_RUN,
    ExtractionChatModel,
    InvalidMemoryExtractionOutput,
    MemoryExtractionResponse,
    TranscriptMessage,
    TranscriptSegment,
    apply_extraction_decisions,
    build_extraction_prompt,
    call_extraction_model,
    segment_transcript_page,
)
from rag_agentic.models.memory import (
    MEMORY_KINDS,
    MemoryExtractionBatch,
    MemoryExtractionFailure,
    MemoryExtractionSession,
    MemoryItem,
    MemoryMessageCursor,
    MemoryScope,
    MemorySubject,
    MemoryTranscriptMessage,
    MemoryTombstone,
    MemoryTopicStat,
)
_logger = logging.getLogger(__name__)
EXTRACTION_LEASE_TTL = timedelta(minutes=10)
EXTRACTION_MAX_SEGMENTS_PER_RUN = 3
EXTRACTION_RELEVANT_CANDIDATES = 15
EXTRACTION_TOPIC_CANDIDATES = 40
EXTRACTION_FOLLOW_UP_DELAY = timedelta(seconds=15)
DEFAULT_EXTRACT_DELAY = timedelta(seconds=90)
DEFAULT_EXTRACT_MIN_INTERVAL = timedelta(seconds=300)


@dataclass(frozen=True, slots=True)
class MemoryExtractionPayload:
    tenant_id: int
    subject_id: str
    session_id: str
    message_id: str = ""
    chat_model_id: str = ""
    language: str = ""
    lf_traceparent: str = ""

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> MemoryExtractionPayload:
        tenant_id = value.get("tenant_id", 0)
        if isinstance(tenant_id, bool) or not isinstance(tenant_id, int):
            raise ValueError("memory extraction tenant_id must be an integer")
        string_values: dict[str, str] = {}
        for name in (
            "subject_id",
            "session_id",
            "message_id",
            "chat_model_id",
            "language",
            "lf_traceparent",
        ):
            item = value.get(name, "")
            if not isinstance(item, str):
                raise ValueError(f"memory extraction {name} must be a string")
            string_values[name] = item
        return cls(tenant_id=tenant_id, **string_values)


@dataclass(frozen=True, slots=True)
class MemoryExtractionConfig:
    enabled: bool = False
    write_mode: str = ""
    extract_model_id: str = ""
    embedding_model_id: str = ""
    vector_recall: bool | None = None
    retrieval_conditioning: bool | None = None
    extract_instructions: str = ""
    max_items: int = 200
    interest_threshold: int = 3
    extract_delay: timedelta = DEFAULT_EXTRACT_DELAY
    extract_min_interval: timedelta = DEFAULT_EXTRACT_MIN_INTERVAL

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> MemoryExtractionConfig:
        enabled = value.get("enabled", False)
        write_mode = value.get("write_mode", "")
        extract_model_id = value.get("extract_model_id", "")
        embedding_model_id = value.get("embedding_model_id", "")
        vector_recall = value.get("vector_recall")
        retrieval_conditioning = value.get("retrieval_conditioning")
        instructions = value.get("extract_instructions", "")
        if not isinstance(enabled, bool):
            raise ValueError("memory config enabled must be a boolean")
        if not isinstance(write_mode, str):
            raise ValueError("memory config write_mode must be a string")
        if not isinstance(extract_model_id, str):
            raise ValueError("memory config extract_model_id must be a string")
        if not isinstance(embedding_model_id, str):
            raise ValueError("memory config embedding_model_id must be a string")
        if vector_recall is not None and not isinstance(vector_recall, bool):
            raise ValueError("memory config vector_recall must be a boolean or null")
        if retrieval_conditioning is not None and not isinstance(retrieval_conditioning, bool):
            raise ValueError("memory config retrieval_conditioning must be a boolean or null")
        if not isinstance(instructions, str):
            raise ValueError("memory config extract_instructions must be a string")
        return cls(
            enabled=enabled,
            write_mode=write_mode,
            extract_model_id=extract_model_id,
            embedding_model_id=embedding_model_id,
            vector_recall=vector_recall,
            retrieval_conditioning=retrieval_conditioning,
            extract_instructions=instructions[:1000],
            max_items=_positive_integer(value.get("max_items"), 200, 2000),
            interest_threshold=_positive_integer(value.get("interest_threshold"), 3, 20),
            extract_delay=timedelta(
                seconds=_positive_integer(value.get("extract_delay_seconds"), 90, 3600, minimum=5)
            ),
            extract_min_interval=timedelta(
                seconds=_positive_integer(
                    value.get("extract_min_interval_seconds"), 300, 86400
                )
            ),
        )

    @property
    def auto_extract_enabled(self) -> bool:
        return self.enabled and self.write_mode == "auto"

    @property
    def retrieval_conditioning_enabled(self) -> bool:
        return self.enabled and self.retrieval_conditioning is not False

    @property
    def effective_max_items(self) -> int:
        return min(self.max_items if self.max_items > 0 else 200, 2000)

    @property
    def effective_interest_threshold(self) -> int:
        return min(self.interest_threshold if self.interest_threshold > 0 else 3, 20)


class ExtractionRepository(Protocol):
    def ensure_subject(self, scope: MemoryScope) -> MemorySubject: ...

    def claim_pending_sessions(
        self, scope: MemoryScope, fallback_session: str, lease_id: str, ttl: timedelta
    ) -> MemoryExtractionBatch | None: ...

    def checkpoint_extraction(
        self,
        scope: MemoryScope,
        lease_id: str,
        extraction: MemoryExtractionSession,
        cursor: MemoryMessageCursor,
        drained: bool,
    ) -> None: ...

    def record_extraction_failure(
        self, scope: MemoryScope, lease_id: str, failure: MemoryExtractionFailure
    ) -> bool: ...

    def finish_extraction(self, scope: MemoryScope, lease_id: str) -> None: ...

    def release_extraction_slot(self, scope: MemoryScope, lease_id: str) -> None: ...

    def has_pending_extraction(self, scope: MemoryScope) -> bool: ...

    def enqueue_pending_session(
        self, scope: MemoryScope, session_id: str, timeout: timedelta
    ) -> tuple[MemorySubject, bool]: ...

    def expire_overdue(self, scope: MemoryScope) -> int: ...

    def list_active_by_kinds(
        self, scope: MemoryScope, kinds: Sequence[str], limit: int = 0
    ) -> list[MemoryItem]: ...

    def list_tombstones(self, scope: MemoryScope, limit: int = 0) -> list[MemoryTombstone]: ...

    def top_topics(self, scope: MemoryScope, limit: int = 0) -> list[MemoryTopicStat]: ...

    def find_active_by_key(self, scope: MemoryScope, normalized_key: str) -> MemoryItem | None: ...

    def supersede_item(self, scope: MemoryScope, item_id: str, superseded_by: str) -> None: ...

    def save_item(
        self,
        scope: MemoryScope,
        item: MemoryItem,
        *,
        replaces_id: str = "",
        pending_limit: int = 200,
    ) -> MemoryItem: ...


class TranscriptRepository(Protocol):
    def list_session_messages_after_cursor(
        self, session_id: str, cursor: MemoryMessageCursor, limit: int
    ) -> list[MemoryTranscriptMessage]: ...

    def list_session_messages_before_time(
        self, session_id: str, before: datetime, limit: int
    ) -> list[MemoryTranscriptMessage]: ...


class ExtractionCancelledError(RuntimeError):
    """The task executor deadline fired before a segment could be committed."""


class MemoryExtractionWorker:
    """Coordinate model calls with durable queue, lease, and cursor state."""

    def __init__(
        self,
        repository: ExtractionRepository,
        message_repository: TranscriptRepository,
        *,
        config_for_tenant: Callable[[int], MemoryExtractionConfig | None],
        model_for_id: Callable[[int, str], ExtractionChatModel],
        after_change: Callable[[MemoryScope], None],
        observe_topics: Callable[
            [MemoryScope, MemoryExtractionConfig, ExtractionChatModel, Sequence[str]], object
        ],
        workspace_model_id: Callable[[int], str] | None = None,
        rank_existing: Callable[
            [MemoryScope, TranscriptSegment, Sequence[MemoryItem]], Sequence[MemoryItem]
        ]
        | None = None,
        on_item_saved: Callable[
            [MemoryScope, MemoryExtractionConfig, MemoryItem], None
        ]
        | None = None,
        after_run: Callable[
            [MemoryScope, MemoryExtractionConfig, MemoryExtractionPayload], None
        ]
        | None = None,
        schedule_task: Callable[[MemoryExtractionPayload, timedelta], None] | None = None,
    ) -> None:
        self._repository = repository
        self._messages = message_repository
        self._config_for_tenant = config_for_tenant
        self._model_for_id = model_for_id
        self._after_change = after_change
        self._observe_topics = observe_topics
        self._workspace_model_id = workspace_model_id or (lambda _tenant_id: "")
        self._rank_existing = rank_existing
        self._on_item_saved = on_item_saved
        self._after_run = after_run
        self._schedule_task = schedule_task

    def schedule_extraction(
        self,
        scope: MemoryScope,
        session_id: str,
        message_id: str,
        chat_model_id: str,
        *,
        language: str = "",
    ) -> bool:
        """Durably enqueue a finished turn for automatic memory extraction."""
        config = self._config_for_tenant(scope.tenant_id)
        if (
            not scope.valid
            or config is None
            or not config.auto_extract_enabled
            or not session_id
            or not message_id
        ):
            return False
        if self._schedule_task is None:
            _logger.warning("memory: no task enqueuer configured, skipping extraction")
            return False
        try:
            subject = self._repository.ensure_subject(scope)
            if not subject.enabled:
                return False
            current_scope = scope.with_generation(subject.extraction_state.generation)
            delay = config.extract_delay
            previous, should_enqueue = self._repository.enqueue_pending_session(
                current_scope,
                session_id,
                config.extract_min_interval + delay + EXTRACTION_LEASE_TTL,
            )
        except Exception:
            _logger.warning("memory: record pending session failed", exc_info=True)
            return False
        if not should_enqueue:
            return False
        if previous.last_extracted_at is not None:
            remaining = config.extract_min_interval - (
                datetime.now(timezone.utc) - _utc(previous.last_extracted_at)
            )
            if remaining > delay:
                delay = remaining
        payload = MemoryExtractionPayload(
            tenant_id=current_scope.tenant_id,
            subject_id=current_scope.subject_id,
            session_id=session_id,
            message_id=message_id,
            chat_model_id=chat_model_id,
            language=language,
        )
        try:
            self._schedule_task(payload, delay)
        except Exception:
            self._release_safely(current_scope, "")
            _logger.warning("memory: enqueue extraction failed", exc_info=True)
            return False
        return True

    def handle(
        self,
        payload: MemoryExtractionPayload | Mapping[str, object],
        *,
        cancellation_event: Event | None = None,
    ) -> None:
        if isinstance(payload, Mapping):
            payload = MemoryExtractionPayload.from_mapping(payload)
        scope = MemoryScope(payload.tenant_id, payload.subject_id)
        if not scope.valid:
            _logger.warning("memory extraction payload has no valid tenant and subject; dropping")
            return

        config = self._config_for_tenant(payload.tenant_id)
        if config is None or not config.auto_extract_enabled:
            self._release_safely(scope, "")
            return

        subject = self._repository.ensure_subject(scope)
        if not subject.enabled:
            self._release_safely(scope, "")
            return
        scope = scope.with_generation(subject.extraction_state.generation)
        lease_id = str(uuid.uuid4())
        batch = self._repository.claim_pending_sessions(
            scope, payload.session_id, lease_id, EXTRACTION_LEASE_TTL
        )
        if batch is None:
            return
        if batch.retry_at is not None:
            delay = max(timedelta(0), _utc(batch.retry_at) - datetime.now(timezone.utc)) + timedelta(seconds=1)
            self._schedule(payload, delay, "active extraction lease")
            return

        retry_error: InvalidMemoryExtractionOutput | None = None
        try:
            _ensure_running(cancellation_event)
            self._repository.expire_overdue(scope)
            processed = 0
            for extraction in batch.sessions:
                _ensure_running(cancellation_event)
                segments, more = self._collect_segments(extraction, subject.extract_cursor)
                if not segments:
                    self._repository.checkpoint_extraction(
                        scope, lease_id, extraction, extraction.cursor, True
                    )
                    continue

                for index, segment in enumerate(segments):
                    _ensure_running(cancellation_event)
                    cursor = MemoryMessageCursor(segment.end, segment.end_id)
                    if segment.lines:
                        try:
                            self._extract_segment(
                                scope, config, payload, segment, cancellation_event
                            )
                        except InvalidMemoryExtractionOutput as error:
                            failure = MemoryExtractionFailure(
                                session=extraction,
                                end=cursor,
                                code="invalid_model_output",
                            )
                            skip = self._repository.record_extraction_failure(
                                scope, lease_id, failure
                            )
                            if not skip:
                                retry_error = error
                                processed += 1
                                break
                            _logger.warning(
                                "skipping invalid memory segment after repeated failures session=%s",
                                extraction.session_id,
                            )

                    drained = not more and index == len(segments) - 1
                    self._repository.checkpoint_extraction(
                        scope, lease_id, extraction, cursor, drained
                    )
                    extraction = replace(extraction, cursor=cursor)
                    processed += 1
                    if processed >= EXTRACTION_MAX_SEGMENTS_PER_RUN:
                        break
                if processed >= EXTRACTION_MAX_SEGMENTS_PER_RUN:
                    break

            self._repository.finish_extraction(scope, lease_id)
            self._schedule_follow_up_if_needed(scope, payload, config)
            if retry_error is not None and self._schedule_task is None:
                raise retry_error
            if self._after_run is not None:
                try:
                    self._after_run(scope, config, payload)
                except Exception:
                    _logger.warning("post-extraction maintenance failed", exc_info=True)
        finally:
            self._release_safely(scope, lease_id)

    def _collect_segments(
        self, extraction: MemoryExtractionSession, cutoff: datetime | None
    ) -> tuple[tuple[TranscriptSegment, ...], bool]:
        messages = self._messages.list_session_messages_after_cursor(
            extraction.session_id,
            extraction.cursor,
            EXTRACT_MAX_MESSAGES_PER_RUN + 1,
        )
        transcript = tuple(
            TranscriptMessage(
                id=message.id,
                role=message.role,
                content=message.content,
                created_at=message.created_at,
            )
            for message in messages
        )
        segments, more = segment_transcript_page(
            extraction.session_id,
            transcript,
            cutoff=cutoff,
        )
        if not segments or not segments[0].lines:
            return segments, more
        previous = self._messages.list_session_messages_before_time(
            extraction.session_id,
            segments[0].lines[0].at,
            16,
        )
        context: list[str] = []
        for message in previous:
            if message.role != "user":
                continue
            created_at = _utc(message.created_at)
            if cutoff is not None and created_at <= _utc(cutoff):
                continue
            content = message.content.strip()
            if content:
                context.append(content[:EXTRACT_MAX_LINE_RUNES])
        if context and EXTRACT_CONTEXT_LINES > 0:
            segments = (
                replace(segments[0], context=tuple(context[-EXTRACT_CONTEXT_LINES:])),
                *segments[1:],
            )
        return segments, more

    def _extract_segment(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        payload: MemoryExtractionPayload,
        segment: TranscriptSegment,
        cancellation_event: Event | None,
    ) -> MemoryExtractionResponse:
        existing = self._repository.list_active_by_kinds(
            scope, MEMORY_KINDS, EXTRACTION_RELEVANT_CANDIDATES + 1
        )
        if len(existing) > EXTRACTION_RELEVANT_CANDIDATES and self._rank_existing is not None:
            existing = list(self._rank_existing(scope, segment, existing))[:EXTRACTION_RELEVANT_CANDIDATES]
        else:
            existing = existing[:EXTRACTION_RELEVANT_CANDIDATES]
        forgotten = self._repository.list_tombstones(scope, 30)
        known_topics = self._repository.top_topics(scope, EXTRACTION_TOPIC_CANDIDATES)

        model_id = config.extract_model_id or payload.chat_model_id or self._workspace_model_id(scope.tenant_id)
        if not model_id:
            raise RuntimeError("no chat model available for memory extraction")
        model = self._model_for_id(scope.tenant_id, model_id)
        response = call_extraction_model(
            model,
            build_extraction_prompt(
                segment,
                existing,
                forgotten,
                known_topics,
                config.extract_instructions,
            ),
        )
        _ensure_running(cancellation_event)
        apply_extraction_decisions(
            self._repository,
            scope,
            segment,
            existing,
            response.memories,
            after_change=self._after_change,
            on_saved=(
                lambda item: self._on_item_saved(scope, config, item)
                if self._on_item_saved is not None
                else None
            ),
            pending_limit=config.effective_max_items,
        )
        try:
            self._observe_topics(scope, config, model, response.topics)
        except Exception:
            # Go topic observation is deliberately best-effort: a topic write
            # must not replay already-applied memory decisions and checkpoints.
            _logger.warning("memory topic observation failed", exc_info=True)
        return response

    def _schedule_follow_up_if_needed(
        self,
        scope: MemoryScope,
        payload: MemoryExtractionPayload,
        config: MemoryExtractionConfig,
    ) -> None:
        if self._schedule_task is None or not self._repository.has_pending_extraction(scope):
            return
        _, should_enqueue = self._repository.enqueue_pending_session(
            scope,
            "",
            config.extract_min_interval + config.extract_delay + EXTRACTION_LEASE_TTL,
        )
        if should_enqueue:
            try:
                self._schedule_task(payload, EXTRACTION_FOLLOW_UP_DELAY)
            except Exception:
                self._release_safely(scope, "")
                raise

    def _schedule(self, payload: MemoryExtractionPayload, delay: timedelta, reason: str) -> None:
        if self._schedule_task is None:
            raise RuntimeError(f"{reason}; no extraction scheduler is configured")
        self._schedule_task(payload, delay)

    def _release_safely(self, scope: MemoryScope, lease_id: str) -> None:
        try:
            self._repository.release_extraction_slot(scope, lease_id)
        except Exception:
            _logger.warning("memory extraction lease release failed", exc_info=True)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _ensure_running(cancellation_event: Event | None) -> None:
    if cancellation_event is not None and cancellation_event.is_set():
        raise ExtractionCancelledError("memory extraction task was cancelled or exceeded its deadline")


def _positive_integer(
    value: object, fallback: int, maximum: int, *, minimum: int = 1
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        value = fallback
    return min(max(value, minimum), maximum)


__all__ = [
    "DEFAULT_EXTRACT_DELAY",
    "DEFAULT_EXTRACT_MIN_INTERVAL",
    "EXTRACTION_FOLLOW_UP_DELAY",
    "EXTRACTION_LEASE_TTL",
    "EXTRACTION_MAX_SEGMENTS_PER_RUN",
    "EXTRACTION_RELEVANT_CANDIDATES",
    "EXTRACTION_TOPIC_CANDIDATES",
    "ExtractionCancelledError",
    "MemoryExtractionConfig",
    "MemoryExtractionPayload",
    "MemoryExtractionWorker",
]
