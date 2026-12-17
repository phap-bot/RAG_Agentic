"""Audio transcription behavior used by knowledge ingestion workflows.

Permanent-document ASR failure policy follows Tencent/WeKnora's
``internal/application/service/knowledge_process.go``; segment locators follow
``knowledge_source_locators.go``. See the repository ``LICENSE`` for upstream
attribution and license terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from collections.abc import MutableMapping
import logging
from threading import Event
from typing import Any, Protocol

from rag_agentic.application.knowledge_process_config import ProcessASRConfig
from rag_agentic.models.transcription_contracts import TranscriptionResult
from rag_agentic.models.transcription_runtime import using_transcription_language
from rag_agentic.source_locations import SourceBlock

logger = logging.getLogger(__name__)


class Transcriber(Protocol):
    def transcribe(
        self,
        audio: bytes,
        file_name: str,
        *,
        cancellation_event: Event | None = None,
    ) -> TranscriptionResult | None: ...


class ASRModelService(Protocol):
    def get_asr_model(self, tenant_id: int, model_id: str) -> Transcriber: ...


class KnowledgeRepository(Protocol):
    def update_knowledge(self, knowledge: MutableMapping[str, Any]) -> None: ...


class AudioDocumentResult(Protocol):
    is_audio: bool
    audio_data: bytes | None
    markdown_content: str
    source_blocks: list[SourceBlock] | None


class AudioProcessingAction(str, Enum):
    NOT_AUDIO = "not_audio"
    TRANSCRIBED = "transcribed"
    FAILED_AND_ACKNOWLEDGED = "failed_and_acknowledged"
    RETRY = "retry"


@dataclass(frozen=True, slots=True)
class AudioProcessingOutcome:
    action: AudioProcessingAction
    error: RuntimeError | None = None


def transcript_with_segments(
    result: TranscriptionResult | None,
) -> tuple[str, list[SourceBlock] | None]:
    """Render timed segments as lines and map each line back to audio time."""
    if result is None:
        return "", None
    if not result.segments:
        return result.text, None

    lines: list[str] = []
    blocks: list[SourceBlock] = []
    position = 0
    for segment in result.segments:
        text = segment.text.strip()
        if not text:
            continue
        if lines:
            position += 1  # The newline between rendered lines.
        end = position + len(text)
        blocks.append(
            SourceBlock(
                start=position,
                end=end,
                locator={
                    "type": "time",
                    "start_ms": int(segment.start * 1000),
                    "end_ms": int(segment.end * 1000),
                },
            )
        )
        lines.append(text)
        position = end

    if not blocks:
        return result.text, None
    return "\n".join(lines), blocks


def transcribe_audio_for_knowledge(
    transcriber: Transcriber,
    audio: bytes,
    file_name: str,
    *,
    language: str = "",
    cancellation_event: Event | None = None,
) -> tuple[str, list[SourceBlock] | None]:
    """Transcribe knowledge-base audio, preserving timed-source locators."""
    with using_transcription_language(language):
        result = transcriber.transcribe(
            audio, file_name, cancellation_event=cancellation_event
        )
    text, blocks = transcript_with_segments(result)
    if not text:
        return "[No speech detected in audio file]", None
    return text, blocks


def process_knowledge_audio_result(
    result: AudioDocumentResult,
    *,
    asr_config: ProcessASRConfig,
    model_service: ASRModelService,
    knowledge_repository: KnowledgeRepository,
    knowledge: MutableMapping[str, Any],
    tenant_id: int,
    file_name: str,
    is_last_retry: bool,
    now: datetime | None = None,
    cancellation_event: Event | None = None,
) -> AudioProcessingOutcome:
    """Apply ProcessDocument's permanent-knowledge ASR branch.

    Missing configuration and model lookup errors fail the knowledge record
    and are acknowledged. Transcription errors remain retryable and only mark
    the record failed on the final queue attempt. Failure-state writes are
    best-effort, matching Go's ignored repository update errors in this branch.
    """
    if not result.is_audio or not result.audio_data:
        return AudioProcessingOutcome(AudioProcessingAction.NOT_AUDIO)

    if not asr_config.is_enabled():
        _fail_knowledge_audio(
            knowledge,
            knowledge_repository,
            "ASR model is not configured for audio transcription",
            now,
        )
        return AudioProcessingOutcome(AudioProcessingAction.FAILED_AND_ACKNOWLEDGED)

    try:
        transcriber = model_service.get_asr_model(tenant_id, asr_config.model_id)
    except Exception as error:
        _fail_knowledge_audio(
            knowledge,
            knowledge_repository,
            f"failed to get ASR model: {error}",
            now,
        )
        return AudioProcessingOutcome(AudioProcessingAction.FAILED_AND_ACKNOWLEDGED)

    try:
        text, blocks = transcribe_audio_for_knowledge(
            transcriber,
            result.audio_data,
            file_name,
            language=asr_config.language,
            cancellation_event=cancellation_event,
        )
    except Exception as error:
        message = f"audio transcription failed: {error}"
        if is_last_retry:
            _fail_knowledge_audio(knowledge, knowledge_repository, message, now)
        retry_error = RuntimeError(message)
        retry_error.__cause__ = error
        return AudioProcessingOutcome(
            AudioProcessingAction.RETRY,
            retry_error,
        )

    result.markdown_content = text
    result.source_blocks = blocks
    result.is_audio = False
    result.audio_data = None
    return AudioProcessingOutcome(AudioProcessingAction.TRANSCRIBED)


def _fail_knowledge_audio(
    knowledge: MutableMapping[str, Any],
    repository: KnowledgeRepository,
    message: str,
    now: datetime | None,
) -> None:
    knowledge["parse_status"] = "failed"
    knowledge["error_message"] = message
    knowledge["updated_at"] = now or datetime.now(timezone.utc)
    try:
        repository.update_knowledge(knowledge)
    except Exception:
        logger.exception("failed to persist audio transcription failure")


def transcribe_temporary_document_audio(
    model_service: ASRModelService,
    tenant_id: int,
    model_id: str,
    audio: bytes,
    file_name: str,
    *,
    cancellation_event: Event | None = None,
) -> tuple[str, None, dict[str, str]]:
    """Parse a temporary audio document using its configured ASR model."""
    if model_id == "":
        raise ValueError("audio transcription model is not configured")
    try:
        transcriber = model_service.get_asr_model(tenant_id, model_id)
    except Exception as exc:
        raise RuntimeError(f"load ASR model: {exc}") from exc
    try:
        result = transcriber.transcribe(
            audio, file_name, cancellation_event=cancellation_event
        )
    except Exception as exc:
        raise RuntimeError(f"transcribe audio: {exc}") from exc
    return result.text, None, {"parser": "asr"}
