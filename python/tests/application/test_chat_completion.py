from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import re

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.chat_completion import (
    ChatCompletionConfig,
    build_chat_options,
    complete_chat,
    complete_knowledge_chat,
    prompt_prefix_fingerprint,
    profile_chat_route_request,
)
from rag_agentic.application.model_governance import (
    ModelBudgetExceededError,
    ModelGovernancePolicy,
    ModelRouteConflictError,
    Price,
    Route,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata as governance_metadata,
    model_circuits,
    model_usage_days,
    model_usage_events,
)
from rag_agentic.models import chat_langfuse
from rag_agentic.models.http_transport import HTTPError
from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    FunctionDef,
    ImageURL,
    Message,
    MessageContentPart,
    Options,
    Tool,
    ToolCall,
    TokenUsage,
)
from rag_agentic.models.model_context_registry import ModelContextRegistry
from rag_agentic.models.usage_log import log_usage
from rag_agentic.models.usage_observer import before_model_retry
from rag_agentic.models.endpoint import TransportError


@dataclass
class RecordingChat:
    response: ChatResponse

    def chat(self, messages, options, *, cancellation_event=None):
        self.messages = messages
        self.options = options
        self.cancellation_event = cancellation_event
        self.metadata = chat_langfuse._llm_call_metadata.get()
        log_usage("chat-model", self.response.usage)
        return self.response


def test_build_chat_options_maps_summary_configuration_and_sanitizes_effort(caplog):
    options = build_chat_options(
        ChatCompletionConfig(
            temperature=0.4,
            top_p=0.8,
            seed=17,
            max_tokens=100,
            max_completion_tokens=80,
            frequency_penalty=0.2,
            presence_penalty=0.3,
            thinking=False,
            reasoning_effort="not-a-real-level",
        ),
        "session-1",
    )

    assert options == Options(
        temperature=0.4,
        top_p=0.8,
        seed=17,
        max_tokens=100,
        max_completion_tokens=80,
        frequency_penalty=0.2,
        presence_penalty=0.3,
        thinking=False,
        prompt_cache_key="session-1",
    )
    assert "ignoring invalid reasoning_effort" in caplog.text


def test_completion_encodes_protocol_decodes_response_and_sets_call_metadata():
    registry = ModelContextRegistry()
    response = ChatResponse(content="Answer with <res://0001>")
    model = RecordingChat(response)
    request_messages = [
        Message(role="system", content="Use evidence."),
        Message(role="user", content="Question"),
    ]
    options = Options(prompt_cache_key="session-a")

    result = complete_chat(
        model,
        request_messages,
        options,
        model_context=registry,
        purpose="knowledge_qa",
    )

    assert result is response
    assert "Resource handle protocol" in model.messages[0].content
    assert model.messages[0].content.startswith("Use evidence.")
    assert model.messages[1].content == "Question"
    assert request_messages[0].content == "Use evidence."
    purpose, fingerprint = model.metadata
    assert purpose == "knowledge_qa"
    assert re.fullmatch(r"[0-9a-f]{16}", fingerprint)
    assert result.content == "Answer with <>"


def test_prefix_fingerprint_ignores_dynamic_turn_content_but_tracks_system_prompt():
    options = Options()
    first = [Message(role="system", content="Stable"), Message(role="user", content="A")]
    changed_turn = [
        Message(role="system", content="Stable"),
        Message(role="user", content="B"),
    ]
    changed_system = [
        Message(role="system", content="Different"),
        Message(role="user", content="A"),
    ]

    assert prompt_prefix_fingerprint(first, options) == prompt_prefix_fingerprint(
        changed_turn, options
    )
    assert prompt_prefix_fingerprint(first, options) != prompt_prefix_fingerprint(
        changed_system, options
    )


def test_route_request_profile_matches_go_token_image_and_provider_state_scan():
    messages = [
        Message(
            role="user",
            content="你好",
            images=["inline-image"],
            multi_content=[
                MessageContentPart(type="text", text="hi"),
                MessageContentPart(type="image_url", image_url=ImageURL("https://img")),
            ],
            tool_calls=[
                ToolCall(
                    function=FunctionCall(name="lookup", arguments="{}"),
                    provider_metadata={"signed": True},
                )
            ],
        )
    ]
    options = Options(
        runtime_notice="notice",
        format={"type": "json_object"},
        tools=[Tool(function=FunctionDef(name="search", description="query", parameters={"q": "string"}))],
    )

    profile = profile_chat_route_request(messages, options)

    expected = 2075
    assert profile.estimated_input_tokens == expected
    assert profile.has_images is True
    assert profile.opaque_provider_state is True


def test_route_request_profile_uses_utf8_runes_and_allows_empty_options():
    profile = profile_chat_route_request([Message(role="user", content="你好")], None)
    assert profile.estimated_input_tokens == 6
    assert profile.has_images is False
    assert profile.opaque_provider_state is False


def test_governed_knowledge_chat_admits_after_slot_and_then_fails_over_to_backup(
    monkeypatch,
):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=42,
            prices={
                "primary": Price("USD", input=1, output=2),
                "backup": Price("USD", input=0.5, output=1),
            },
            routes=(Route("primary", ("backup",), 1, 30, 10),),
        )
    )

    records = {
        model_id: {
            "id": model_id,
            "name": model_id,
            "type": "KnowledgeQA",
            "status": "active",
            "source": "local",
            "parameters": {"provider": "local", "context_window": 1000, "max_output_tokens": 32},
        }
        for model_id in ("primary", "backup")
    }

    timeline = []

    class TrackedChat:
        def __init__(self, model_id, inner):
            self.model_id = model_id
            self.inner = inner

        def acquire_for_call(self):
            timeline.append(("acquire", self.model_id))
            return self, lambda: timeline.append(("release", self.model_id))

        def chat(self, messages, options, *, cancellation_event=None):
            timeline.append(("call", self.model_id))
            return self.inner.chat(
                messages, options, cancellation_event=cancellation_event
            )

    reserve_attempt = repository.reserve_attempt_atomic

    def tracked_reserve(**kwargs):
        timeline.append(("reserve", kwargs["event"]["model_id"]))
        return reserve_attempt(**kwargs)

    monkeypatch.setattr(repository, "reserve_attempt_atomic", tracked_reserve)

    class RoutedModelService:
        def __init__(self):
            self.calls = []

        def get_model_by_id(self, tenant_id, model_id):
            assert tenant_id == 42
            return records[model_id]

        def get_chat_model(self, tenant_id, model_id):
            assert tenant_id == 42
            self.calls.append(model_id)
            if model_id == "primary":
                class RateLimited:
                    def chat(self, _messages, _options, *, cancellation_event=None):
                        assert cancellation_event is not None
                        raise HTTPError(429, "busy", {})

                return TrackedChat(model_id, RateLimited())
            return TrackedChat(
                model_id,
                RecordingChat(
                    ChatResponse(
                        content="backup answer",
                        usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
                    )
                ),
            )

    now = datetime(2026, 12, 8, 10, tzinfo=timezone.utc)
    clock_values = iter(
        [now, now + timedelta(milliseconds=500), now + timedelta(seconds=1), now + timedelta(seconds=2)]
    )
    service = RoutedModelService()
    response = complete_knowledge_chat(
        service,
        tenant_id=42,
        model_id="primary",
        session_id="session-42",
        config=ChatCompletionConfig(max_completion_tokens=16),
        messages=[Message(role="user", content="question")],
        governance_repository=repository,
        now=lambda: next(clock_values),
    )

    assert response.content == "backup answer"
    assert service.calls == ["primary", "backup"]
    assert timeline == [
        ("acquire", "primary"),
        ("reserve", "primary"),
        ("call", "primary"),
        ("release", "primary"),
        ("acquire", "backup"),
        ("reserve", "backup"),
        ("call", "backup"),
        ("release", "backup"),
    ]
    with repository._sessions() as session:
        events = session.execute(
            select(model_usage_events).order_by(model_usage_events.c.attempt)
        ).all()
        counters = session.execute(select(model_usage_days)).all()
        circuits = session.execute(select(model_circuits)).all()
    assert [(event.model_id, event.status, event.reason) for event in events] == [
        ("primary", "failed", "rate_limit"),
        ("backup", "success", ""),
    ]
    assert all(event.call_id == events[0].call_id for event in events)
    assert {
        (row.scope, row.target, row.calls, row.tokens)
        for row in counters
    } == {
        ("source", "chat", 2, 7),
        ("purpose", "knowledge_qa", 2, 7),
        ("kind", "chat", 2, 7),
        ("tenant", "", 2, 7),
        ("model", "primary", 1, 0),
        ("model", "backup", 1, 7),
    }
    assert len(circuits) == 1
    assert circuits[0].model_id == "primary"
    engine.dispose()


def test_governed_chat_pins_opaque_continuation_to_issuing_backup():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=42,
            routes=(Route("primary", ("backup",), 2, 30, 0),),
        )
    )
    records = {
        model_id: {
            "id": model_id,
            "name": model_id,
            "type": "KnowledgeQA",
            "status": "active",
            "source": "local",
            "parameters": {"provider": "local", "max_output_tokens": 32},
        }
        for model_id in ("primary", "backup")
    }

    class RoutedModelService:
        def __init__(self):
            self.calls = []

        def get_model_by_id(self, _tenant_id, model_id):
            return records[model_id]

        def get_chat_model(self, _tenant_id, model_id):
            self.calls.append(model_id)
            if model_id == "primary":
                class RateLimited:
                    def chat(self, *_args, **_kwargs):
                        raise HTTPError(429, "busy", {})

                return RateLimited()
            return RecordingChat(
                ChatResponse(
                    content="backup response",
                    reasoning_signature="signed-by-backup",
                    usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
                )
            )

    service = RoutedModelService()
    first = complete_knowledge_chat(
        service,
        tenant_id=42,
        model_id="primary",
        session_id="replay-session",
        config=ChatCompletionConfig(max_completion_tokens=16),
        messages=[Message(role="user", content="start")],
        governance_repository=repository,
    )
    assert first.replay_model_key.endswith(":backup")

    continuation = Message(
        role="assistant",
        reasoning_signature=first.reasoning_signature,
        replay_model_key=first.replay_model_key,
    )
    assert "replay_model_key" not in continuation.to_wire()
    before = len(service.calls)
    second = complete_knowledge_chat(
        service,
        tenant_id=42,
        model_id="primary",
        session_id="replay-session",
        config=ChatCompletionConfig(max_completion_tokens=16),
        messages=[continuation, Message(role="tool", content="tool result")],
        governance_repository=repository,
    )

    assert service.calls[before:] == ["backup"]
    assert second.replay_model_key == first.replay_model_key

    # Reusing an ID after changing its provider identity must not replay state
    # signed by the previous version of that backup model.
    records["backup"]["name"] = "edited backup"
    before = len(service.calls)
    with pytest.raises(ModelRouteConflictError, match="model route changed"):
        complete_knowledge_chat(
            service,
            tenant_id=42,
            model_id="primary",
            session_id="replay-session",
            config=ChatCompletionConfig(max_completion_tokens=16),
            messages=[continuation, Message(role="tool", content="tool result")],
            governance_repository=repository,
        )
    assert service.calls[before:] == []
    engine.dispose()


def test_governed_chat_reserves_and_settles_each_provider_internal_retry():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(ModelGovernancePolicy(tenant_id=42))

    class RetryingModel:
        def chat(self, _messages, _options, *, cancellation_event=None):
            before_model_retry(TransportError("read response", OSError("cut off")))
            usage = TokenUsage(prompt_tokens=8, completion_tokens=3, total_tokens=11)
            log_usage("retry-model", usage)
            return ChatResponse(content="retried answer", usage=usage)

    class ModelService:
        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "type": "KnowledgeQA",
                "status": "active",
                "source": "local",
                "parameters": {"provider": "local", "max_output_tokens": 32},
            }

        def get_chat_model(self, _tenant_id, _model_id):
            return RetryingModel()

    response = complete_knowledge_chat(
        ModelService(),
        tenant_id=42,
        model_id="retry-model",
        session_id="retry-session",
        config=ChatCompletionConfig(max_completion_tokens=16),
        messages=[Message(role="user", content="question")],
        governance_repository=repository,
    )

    assert response.content == "retried answer"
    with repository._sessions() as session:
        events = session.execute(
            select(model_usage_events).order_by(model_usage_events.c.attempt)
        ).all()
    assert [(event.attempt, event.status, event.reason) for event in events] == [
        (1, "failed", "transport"),
        (2, "success", ""),
    ]
    assert events[0].call_id == events[1].call_id
    assert events[1].total_tokens == 11
    engine.dispose()


def test_governed_chat_rejects_provider_retry_before_second_paid_send():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(ModelGovernancePolicy(tenant_id=42))

    class RetryBudgetRepository:
        def __init__(self):
            self.reservations = 0
            self.settlements = []

        def get_policy(self, tenant_id):
            return repository.get_policy(tenant_id)

        def reserve_attempt_atomic(self, **kwargs):
            self.reservations += 1
            if self.reservations == 2:
                return {}, "budget"
            return repository.reserve_attempt_atomic(**kwargs)

        def settle_attempt_atomic(self, **kwargs):
            self.settlements.append(kwargs)
            return repository.settle_attempt_atomic(**kwargs)

    class RetryModel:
        sends = 0

        def chat(self, _messages, _options, *, cancellation_event=None):
            self.sends += 1
            before_model_retry(TransportError("read response", OSError("cut off")))
            self.sends += 1
            return ChatResponse(content="must not send")

    class ModelService:
        model = RetryModel()

        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "type": "KnowledgeQA",
                "status": "active",
                "source": "local",
                "parameters": {"provider": "local", "max_output_tokens": 32},
            }

        def get_chat_model(self, _tenant_id, _model_id):
            return self.model

    attempts = RetryBudgetRepository()
    service = ModelService()
    with pytest.raises(ModelBudgetExceededError, match="model budget exceeded"):
        complete_knowledge_chat(
            service,
            tenant_id=42,
            model_id="retry-model",
            session_id="retry-budget",
            config=ChatCompletionConfig(max_completion_tokens=16),
            messages=[Message(role="user", content="question")],
            governance_repository=attempts,
        )

    assert service.model.sends == 1
    assert attempts.reservations == 2
    assert len(attempts.settlements) == 1
    assert attempts.settlements[0]["updates"]["reason"] == "transport"
    engine.dispose()


def test_governed_knowledge_chat_does_not_replay_opaque_provider_state():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=42,
            routes=(Route("primary", ("backup",), 1, 30, 10),),
        )
    )

    class OpaqueModelService:
        def __init__(self):
            self.calls = []

        def get_model_by_id(self, _tenant_id, model_id):
            return {
                "id": model_id,
                "name": model_id,
                "type": "KnowledgeQA",
                "status": "active",
                "source": "local",
                "parameters": {"provider": "local", "max_output_tokens": 16},
            }

        def get_chat_model(self, _tenant_id, model_id):
            self.calls.append(model_id)

            class Failed:
                def chat(self, _messages, _options, *, cancellation_event=None):
                    raise HTTPError(429, "busy", {})

            return Failed()

    service = OpaqueModelService()
    with pytest.raises(HTTPError):
        complete_knowledge_chat(
            service,
            tenant_id=42,
            model_id="primary",
            session_id="session-42",
            config=ChatCompletionConfig(max_completion_tokens=16),
            messages=[Message(role="assistant", reasoning_signature="signed-state")],
            governance_repository=repository,
            shared_model=True,
        )
    assert service.calls == ["primary"]
    with repository._sessions() as session:
        events = session.execute(select(model_usage_events)).all()
    assert len(events) == 1
    assert events[0].source == "shared"
    assert events[0].session_id == ""
    engine.dispose()


def test_governed_chat_uses_resolved_catalog_price_when_policy_has_no_override():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(ModelGovernancePolicy(tenant_id=42))
    record = {
        "id": "catalog-model",
        "name": "deepseek-v4-pro",
        "type": "KnowledgeQA",
        "status": "active",
        "source": "remote",
        "parameters": {
            "provider": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "test-key",
        },
    }

    class CatalogModelService:
        def get_model_by_id(self, _tenant_id, _model_id):
            return record

        def get_chat_model(self, _tenant_id, _model_id):
            return RecordingChat(
                ChatResponse(
                    content="priced answer",
                    usage=TokenUsage(prompt_tokens=5, completion_tokens=2, total_tokens=7),
                )
            )

    result = complete_knowledge_chat(
        CatalogModelService(),
        tenant_id=42,
        model_id="catalog-model",
        session_id="session-42",
        config=ChatCompletionConfig(max_completion_tokens=16),
        messages=[Message(role="user", content="question")],
        governance_repository=repository,
    )
    assert result.content == "priced answer"
    with repository._sessions() as session:
        event = session.execute(select(model_usage_events)).one()
    assert event.provider == "deepseek"
    assert event.currency == "USD"
    assert event.cost_micros == 8
    assert '"input":0.66' in event.price
    engine.dispose()


def test_governed_chat_settles_provider_usage_before_context_decode():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    governance_metadata.create_all(engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    repository.save_policy(ModelGovernancePolicy(tenant_id=42))
    record = {
        "id": "chat-model",
        "name": "chat-model",
        "type": "KnowledgeQA",
        "status": "active",
        "source": "local",
        "parameters": {"provider": "local"},
    }

    class ModelService:
        def get_model_by_id(self, _tenant_id, _model_id):
            return record

        def get_chat_model(self, _tenant_id, _model_id):
            return RecordingChat(
                ChatResponse(
                    content="answer",
                    usage=TokenUsage(prompt_tokens=4, completion_tokens=2, total_tokens=6),
                )
            )

    class BrokenDecodeRegistry(ModelContextRegistry):
        def decode_response(self, _response):
            raise ValueError("context decode failed")

    with pytest.raises(ValueError, match="context decode failed"):
        complete_knowledge_chat(
            ModelService(),
            tenant_id=42,
            model_id="chat-model",
            session_id="session-42",
            config=ChatCompletionConfig(max_completion_tokens=16),
            messages=[Message(role="user", content="question")],
            model_context=BrokenDecodeRegistry(),
            governance_repository=repository,
        )
    with repository._sessions() as session:
        event = session.execute(select(model_usage_events)).one()
    assert event.status == "success"
    assert event.total_tokens == 6
    engine.dispose()


def test_provider_failure_propagates_and_call_metadata_is_reset():
    class FailedChat:
        def chat(self, _messages, _options):
            raise RuntimeError("provider rejected request")

    with pytest.raises(RuntimeError, match="provider rejected request"):
        complete_chat(FailedChat(), [Message(role="system", content="policy")], Options())

    assert chat_langfuse._llm_call_metadata.get() == ("", "")


def test_knowledge_completion_resolves_tenant_model_and_applies_session_settings(caplog):
    caplog.set_level(logging.INFO, logger="rag_agentic.models.api")
    model = RecordingChat(ChatResponse(content="answer"))

    class ModelService:
        def get_chat_model(self, tenant_id, model_id):
            assert (tenant_id, model_id) == (42, "chat-model")
            return model

    result = complete_knowledge_chat(
        ModelService(),
        tenant_id=42,
        model_id="chat-model",
        session_id="session-42",
        config=ChatCompletionConfig(max_completion_tokens=512, reasoning_effort="high"),
        messages=[Message(role="system", content="policy")],
    )

    assert result.content == "answer"
    assert model.options.max_completion_tokens == 512
    assert model.options.reasoning_effort == "high"
    assert model.options.prompt_cache_key == "session-42"
    assert "session_id=session-42" in caplog.text
