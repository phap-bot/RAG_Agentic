from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

import pytest

from rag_agentic.application.governed_media import GovernedASR, GovernedVLM
from rag_agentic.application.model_service import ModelService
from rag_agentic.application.model_governance import (
    ModelBudgetExceededError,
    ModelGovernancePolicy,
    Price,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata as governance_metadata,
    model_usage_events,
)
from rag_agentic.models.api import TokenUsage
from rag_agentic.models.endpoint import TransportError
from rag_agentic.models.transcription_contracts import TranscriptionResult, TranscriptionSegment
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.usage_observer import before_model_retry


def _repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=42,
            prices={"vlm-1": Price("USD", input=1.0, output=2.0)},
        )
    )
    return engine, repository


def _record():
    return {
        "id": "vlm-1",
        "name": "vision-model",
        "type": "VLLM",
        "source": "local",
        "parameters": {"provider": "local"},
    }


def test_governed_vlm_reserves_and_settles_reported_provider_usage():
    engine, repository = _repository()

    class VLM:
        def predict_with_options(self, images, prompt, options, *, cancellation_event=None):
            log_usage(
                "vision-model",
                TokenUsage(prompt_tokens=101, completion_tokens=9, total_tokens=110),
            )
            return "recognized text"

    result = GovernedVLM(VLM(), repository, 42, _record()).predict(
        [b"image"], "read this"
    )

    assert result == "recognized text"
    with repository._sessions() as session:
        event = session.execute(select(model_usage_events)).first()
    assert event.kind == "vlm"
    assert event.status == "success"
    assert event.quality == "reported"
    assert (event.input_tokens, event.output_tokens, event.total_tokens) == (101, 9, 110)
    assert event.cost_micros == 119
    engine.dispose()


def test_governed_vlm_estimates_usage_when_provider_reports_none():
    engine, repository = _repository()

    class VLM:
        def predict_with_options(self, _images, _prompt, _options, *, cancellation_event=None):
            return "recognized text"

    result = GovernedVLM(VLM(), repository, 42, _record()).predict([], "read this")

    assert result == "recognized text"
    with repository._sessions() as session:
        event = session.execute(select(model_usage_events)).first()
    assert event.quality == "estimated"
    assert event.input_tokens > 0
    assert event.output_tokens > 0
    engine.dispose()


def test_governed_vlm_admits_provider_retry_before_second_send():
    engine, repository = _repository()

    class RetryBudgetRepository:
        def __init__(self):
            self.reservations = 0

        def get_policy(self, tenant_id):
            return repository.get_policy(tenant_id)

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations += 1
            if self.reservations == 2:
                return {}, "budget"
            return repository.reserve_attempt_atomic(**kwargs)

        def settle_attempt_atomic(self, **kwargs):
            return repository.settle_attempt_atomic(**kwargs)

    class RetryingVLM:
        sends = 0

        def predict_with_options(self, _images, _prompt, _options, *, cancellation_event=None):
            self.sends += 1
            before_model_retry(TransportError("read response", OSError("cut off")))
            self.sends += 1
            return "must not be sent"

    vlm = RetryingVLM()
    with pytest.raises(ModelBudgetExceededError, match="model budget exceeded"):
        GovernedVLM(vlm, RetryBudgetRepository(), 42, _record()).predict([], "read this")

    assert vlm.sends == 1
    with repository._sessions() as session:
        events = session.execute(
            select(model_usage_events).order_by(model_usage_events.c.attempt)
        ).all()
    assert [(event.attempt, event.status, event.reason) for event in events] == [
        (1, "failed", "transport")
    ]
    engine.dispose()


def test_model_service_installs_governance_decorator_on_vlm():
    engine, repository = _repository()

    class Models:
        def get_by_id(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (42, "vlm-1")
            return _record()

    class VLM:
        def predict_with_options(self, _images, _prompt, _options, *, cancellation_event=None):
            return "recognized text"

    service = ModelService(
        Models(),
        vlm_factory=lambda _config: VLM(),
        model_governance_repository=repository,
    )

    assert isinstance(service.get_vlm_model(42, "vlm-1"), GovernedVLM)
    engine.dispose()


def test_governed_asr_settles_audio_duration_without_token_estimates():
    engine, repository = _repository()

    class ASR:
        def transcribe(self, _audio, _file_name, *, cancellation_event=None):
            return TranscriptionResult(
                "spoken words",
                [TranscriptionSegment(0.0, 3.25, "spoken words")],
            )

    result = GovernedASR(ASR(), repository, 42, _record()).transcribe(
        b"audio", "memo.wav"
    )

    assert result.text == "spoken words"
    with repository._sessions() as session:
        event = session.execute(select(model_usage_events)).first()
    assert event.kind == "asr"
    assert event.status == "success"
    assert event.quality == "reported"
    assert event.audio_ms == 3250
    assert event.total_tokens == 0
    engine.dispose()


def test_model_service_installs_governance_decorator_on_asr():
    engine, repository = _repository()

    class Models:
        def get_by_id(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (42, "vlm-1")
            record = _record()
            record["type"] = "ASR"
            return record

    class ASR:
        def transcribe(self, _audio, _file_name, *, cancellation_event=None):
            return TranscriptionResult("spoken words", duration=2.0)

    service = ModelService(
        Models(),
        transcriber_factory=lambda _config: ASR(),
        model_governance_repository=repository,
    )

    assert isinstance(service.get_asr_model(42, "vlm-1"), GovernedASR)
    engine.dispose()
