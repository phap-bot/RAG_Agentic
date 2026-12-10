import pytest

from rag_agentic.application.audio_transcription import (
    transcribe_temporary_document_audio,
    transcribe_audio_for_knowledge,
    transcript_with_segments,
)
from rag_agentic.models.transcription_contracts import (
    TranscriptionResult,
    TranscriptionSegment,
)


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
    assert [(block.locator.type, block.locator.start_ms, block.locator.end_ms) for block in blocks] == [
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
