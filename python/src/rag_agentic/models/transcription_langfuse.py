"""Langfuse generation wrapper for speech-to-text model calls."""

from __future__ import annotations

from opentelemetry import context as otel_context

from rag_agentic.tracing.langfuse import (
    GenerationOptions,
    Manager,
    TokenUsage,
    get_manager,
)


class LangfuseTranscriber:
    def __init__(self, inner, manager: Manager | None = None):
        self._inner = inner
        self._manager = manager

    @property
    def inner(self):
        return self._inner

    @property
    def manager(self) -> Manager | None:
        return self._manager or get_manager()

    def get_model_name(self) -> str:
        return self._inner.get_model_name()

    def get_model_id(self) -> str:
        return self._inner.get_model_id()

    def transcribe(self, audio: bytes, file_name: str, *, cancellation_event=None):
        manager = self.manager
        if manager is None or not manager.enabled:
            return self._inner.transcribe(
                audio, file_name, cancellation_event=cancellation_event
            )
        ctx, generation = manager.start_generation(
            otel_context.get_current(),
            GenerationOptions(
                name="asr.transcribe",
                model=self.get_model_name(),
                input={"file_name": file_name, "audio_size": len(audio)},
                metadata={"model_id": self.get_model_id(), "audio_size": len(audio)},
            ),
        )
        token = otel_context.attach(ctx)
        try:
            result = self._inner.transcribe(
                audio, file_name, cancellation_event=cancellation_event
            )
        except BaseException as error:
            generation.finish(error=error)
            raise
        finally:
            otel_context.detach(token)
        duration = result.duration
        if duration == 0 and result.segments:
            duration = result.segments[-1].end
        output = {"text": result.text, "segment_count": len(result.segments)}
        usage = None
        if duration > 0:
            seconds = int(duration + 0.5)
            output["duration_seconds"] = duration
            usage = TokenUsage(output=seconds, total=seconds, unit="SECONDS")
        generation.finish(output, usage)
        return result

    def __getattr__(self, name):
        return getattr(self._inner, name)


def wrap_langfuse_transcriber(transcriber, manager: Manager | None = None):
    if transcriber is None:
        return None
    active = manager or get_manager()
    if active is None or not active.enabled:
        return transcriber
    return LangfuseTranscriber(transcriber, active)
