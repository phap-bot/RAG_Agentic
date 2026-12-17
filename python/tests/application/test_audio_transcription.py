import pytest

from rag_agentic.application.audio_transcription import (
    AudioProcessingAction,
    process_knowledge_audio_result,
    transcribe_temporary_document_audio,
    transcribe_audio_for_knowledge,
    transcript_with_segments,
)
from rag_agentic.application.knowledge_chunking import prepare_knowledge_chunks
from rag_agentic.application.knowledge_process_config import ProcessASRConfig
from rag_agentic.chunking import default_config
from rag_agentic.models.transcription_contracts import (
    TranscriptionResult,
    TranscriptionSegment,
)
from rag_agentic.source_locations import SourceBlock


def test_transcript_with_segments_preserves_unicode_offsets_and_audio_times():
    text, blocks = transcript_with_segments(
        TranscriptionResult(
            text="full transcript",
            segments=[
                TranscriptionSegment(0, 1.25, "  🙂 hey  "),
                TranscriptionSegment(1.25, 1.5, "   "),
                TranscriptionSegment(1.5, 2.25, "世界"),
            ],
        )
    )

    assert text == "🙂 hey\n世界"
    assert [(block.start, block.end) for block in blocks] == [(0, 5), (6, 8)]
    assert [
        (block.locator["type"], block.locator["start_ms"], block.locator["end_ms"])
        for block in blocks
    ] == [
        ("time", 0, 1250),
        ("time", 1500, 2250),
    ]


@pytest.mark.parametrize(
    "result",
    [
        None,
        TranscriptionResult(text="plain transcript"),
        TranscriptionResult(
            text="fallback transcript",
            segments=[TranscriptionSegment(0, 1, " ")],
        ),
    ],
)
def test_transcript_without_usable_segments_uses_plain_text_without_locators(result):
    text, blocks = transcript_with_segments(result)

    expected = "" if result is None else result.text
    assert text == expected
    assert blocks is None


def test_knowledge_transcription_scopes_language_and_marks_silent_audio():
    class Transcriber:
        def __init__(self):
            self.call = None

        def transcribe(self, audio, file_name, *, cancellation_event=None):
            from rag_agentic.models.transcription_runtime import _language

            self.call = (audio, file_name, _language())
            return TranscriptionResult(text="")

    transcriber = Transcriber()
    text, blocks = transcribe_audio_for_knowledge(
        transcriber, b"audio", "meeting.wav", language=" zh-CN "
    )

    assert transcriber.call == (b"audio", "meeting.wav", "zh-CN")
    assert text == "[No speech detected in audio file]"
    assert blocks is None


def test_knowledge_transcription_restores_language_context_after_failure():
    class FailingTranscriber:
        def transcribe(self, *_args, **_kwargs):
            raise RuntimeError("provider unavailable")

    with pytest.raises(RuntimeError, match="provider unavailable"):
        transcribe_audio_for_knowledge(
            FailingTranscriber(), b"audio", "meeting.wav", language="ja"
        )

    from rag_agentic.models.transcription_runtime import _language

    assert _language() == ""


class _AudioKnowledgeRepository:
    def __init__(self, error=None):
        self.updates = []
        self.error = error

    def update_knowledge(self, knowledge):
        if self.error:
            raise self.error
        self.updates.append(dict(knowledge))


class _AudioModelService:
    def __init__(self, transcriber=None, error=None):
        self.transcriber = transcriber
        self.error = error
        self.lookups = []

    def get_asr_model(self, tenant_id, model_id):
        self.lookups.append((tenant_id, model_id))
        if self.error:
            raise self.error
        return self.transcriber


def _audio_result(audio=b"audio"):
    from types import SimpleNamespace

    return SimpleNamespace(
        is_audio=True,
        audio_data=audio,
        markdown_content="audio placeholder",
        source_blocks=None,
    )


def test_process_audio_result_marks_missing_configuration_failed_and_acks():
    result = _audio_result()
    knowledge = {}
    repository = _AudioKnowledgeRepository()
    models = _AudioModelService()

    outcome = process_knowledge_audio_result(
        result,
        asr_config=ProcessASRConfig(),
        model_service=models,
        knowledge_repository=repository,
        knowledge=knowledge,
        tenant_id=42,
        file_name="meeting.wav",
        is_last_retry=False,
    )

    assert outcome.action is AudioProcessingAction.FAILED_AND_ACKNOWLEDGED
    assert knowledge["parse_status"] == "failed"
    assert knowledge["error_message"] == "ASR model is not configured for audio transcription"
    assert len(repository.updates) == 1
    assert models.lookups == []


def test_process_audio_result_model_lookup_failure_is_acknowledged():
    knowledge = {}
    outcome = process_knowledge_audio_result(
        _audio_result(),
        asr_config=ProcessASRConfig(enabled=True, model_id="asr-1"),
        model_service=_AudioModelService(error=LookupError("model missing")),
        knowledge_repository=_AudioKnowledgeRepository(),
        knowledge=knowledge,
        tenant_id=9,
        file_name="call.wav",
        is_last_retry=False,
    )
    assert outcome.action is AudioProcessingAction.FAILED_AND_ACKNOWLEDGED
    assert knowledge["error_message"] == "failed to get ASR model: model missing"


@pytest.mark.parametrize("is_last_retry", [False, True])
def test_process_audio_result_transcription_failure_obeys_retry_state(is_last_retry):
    class FailingASR:
        def transcribe(self, *_args, **_kwargs):
            raise RuntimeError("provider unavailable")

    knowledge = {"parse_status": "processing", "error_message": ""}
    repository = _AudioKnowledgeRepository()
    outcome = process_knowledge_audio_result(
        _audio_result(),
        asr_config=ProcessASRConfig(enabled=True, model_id="asr-1"),
        model_service=_AudioModelService(transcriber=FailingASR()),
        knowledge_repository=repository,
        knowledge=knowledge,
        tenant_id=9,
        file_name="call.wav",
        is_last_retry=is_last_retry,
    )

    assert outcome.action is AudioProcessingAction.RETRY
    assert str(outcome.error) == "audio transcription failed: provider unavailable"
    assert isinstance(outcome.error.__cause__, RuntimeError)
    assert str(outcome.error.__cause__) == "provider unavailable"
    assert knowledge.get("parse_status") == ("failed" if is_last_retry else "processing")
    assert len(repository.updates) == int(is_last_retry)


def test_process_audio_result_transcribes_and_uses_shared_source_locator_contract():
    class ASR:
        def transcribe(self, audio, file_name, *, cancellation_event=None):
            assert audio == b"audio"
            assert file_name == "call.wav"
            return TranscriptionResult(
                text="ignored full text",
                segments=[TranscriptionSegment(0.2, 1.25, " 你好🙂 ")],
            )

    result = _audio_result()
    knowledge = {"parse_status": "processing"}
    outcome = process_knowledge_audio_result(
        result,
        asr_config=ProcessASRConfig(enabled=True, model_id="asr-1", language="zh"),
        model_service=_AudioModelService(transcriber=ASR()),
        knowledge_repository=_AudioKnowledgeRepository(),
        knowledge=knowledge,
        tenant_id=9,
        file_name="call.wav",
        is_last_retry=False,
    )

    assert outcome.action is AudioProcessingAction.TRANSCRIBED
    assert result.markdown_content == "你好🙂"
    assert result.is_audio is False
    assert result.audio_data is None
    assert result.source_blocks[0].start == 0
    assert result.source_blocks[0].end == 3
    assert isinstance(result.source_blocks[0], SourceBlock)
    assert result.source_blocks[0].locator == {
        "type": "time",
        "start_ms": 200,
        "end_ms": 1250,
    }
    chunk_plan = prepare_knowledge_chunks(
        result.markdown_content,
        default_config(),
        source_blocks=result.source_blocks,
    )
    assert chunk_plan.chunks[0].source_locators[0]["type"] == "time"
    assert chunk_plan.chunks[0].source_locators[0]["start_ms"] == 200


def test_process_audio_result_failure_write_is_best_effort():
    outcome = process_knowledge_audio_result(
        _audio_result(),
        asr_config=ProcessASRConfig(),
        model_service=_AudioModelService(),
        knowledge_repository=_AudioKnowledgeRepository(error=RuntimeError("db down")),
        knowledge={},
        tenant_id=9,
        file_name="call.wav",
        is_last_retry=False,
    )
    assert outcome.action is AudioProcessingAction.FAILED_AND_ACKNOWLEDGED


def test_temporary_document_asr_returns_raw_text_and_parser_metadata():
    class ASR:
        def __init__(self):
            self.call = None

        def transcribe(self, audio, file_name, *, cancellation_event=None):
            from rag_agentic.models.transcription_runtime import _language

            self.call = (audio, file_name, _language())
            return TranscriptionResult(
                text="raw transcript",
                segments=[TranscriptionSegment(0, 1, "ignored timed segment")],
            )

    class ModelService:
        def __init__(self, asr):
            self.asr = asr
            self.call = None

        def get_asr_model(self, tenant_id, model_id):
            self.call = (tenant_id, model_id)
            return self.asr

    asr = ASR()
    models = ModelService(asr)

    parsed = transcribe_temporary_document_audio(
        models, 42, "asr-row", b"audio bytes", "memo.wav"
    )

    assert models.call == (42, "asr-row")
    assert asr.call == (b"audio bytes", "memo.wav", "")
    assert parsed == ("raw transcript", None, {"parser": "asr"})


def test_temporary_document_asr_requires_model_id_before_lookup():
    class ModelService:
        def get_asr_model(self, *_args):
            raise AssertionError("model lookup must not run")

    with pytest.raises(ValueError, match="audio transcription model is not configured"):
        transcribe_temporary_document_audio(
            ModelService(), 42, "", b"audio", "memo.wav"
        )


def test_temporary_document_asr_wraps_lookup_and_transcription_errors():
    class LookupFailure:
        def get_asr_model(self, *_args):
            raise LookupError("model missing")

    with pytest.raises(RuntimeError, match="load ASR model: model missing") as lookup:
        transcribe_temporary_document_audio(
            LookupFailure(), 42, "missing", b"audio", "memo.wav"
        )
    assert isinstance(lookup.value.__cause__, LookupError)

    class TranscriptionFailure:
        def get_asr_model(self, *_args):
            class ASR:
                def transcribe(self, *_args, **_kwargs):
                    raise RuntimeError("provider unavailable")

            return ASR()

    with pytest.raises(
        RuntimeError, match="transcribe audio: provider unavailable"
    ) as transcription:
        transcribe_temporary_document_audio(
            TranscriptionFailure(), 42, "asr-row", b"audio", "memo.wav"
        )
    assert isinstance(transcription.value.__cause__, RuntimeError)
