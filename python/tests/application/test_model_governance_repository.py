import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.model_governance import (
    Budget,
    InvalidModelPolicyError,
    ModelGovernancePolicy,
    ModelGovernancePolicyService,
    ModelPolicyRevisionConflictError,
    Price,
    Route,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata,
    model_usage_days,
    model_usage_events,
)


@pytest.fixture
def repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    yield SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    engine.dispose()


def usage_event(event_id="event-1"):
    return {
        "id": event_id, "tenant_id": 17, "call_id": event_id,
        "started_ms": 1_797_724_800_000, "day": "2026-12-08",
        "duration_ms": 0, "model_id": "chat-a", "primary_id": "chat-a",
        "model_name": "Chat A", "provider": "openai", "kind": "chat",
        "attempt": 1, "trigger_reason": "", "status": "pending", "reason": "",
        "source": "chat", "purpose": "", "principal": "", "api_key_id": "",
        "channel_id": "", "agent_id": "", "session_id": "", "kb_id": "",
        "document_id": "", "data_source_id": "", "task_id": "", "automation_id": "",
        "quality": "unknown", "input_tokens": 0, "output_tokens": 0,
        "total_tokens": 0, "cache_read": 0, "cache_write": 0, "audio_ms": 0,
        "cost_micros": 0, "currency": "USD", "price": "{}",
        "reserved_tokens": 0, "reserved_micros": 0,
    }


class ModelInventory:
    def list_for_tenant(self, tenant_id):
        assert tenant_id == 17
        return [
            {"id": "chat-a", "type": "KnowledgeQA", "status": "active"},
            {"id": "chat-b", "type": "KnowledgeQA", "status": "active"},
        ]


def test_policy_read_defaults_to_empty_workspace_policy(repository):
    assert repository.get_policy(17) == ModelGovernancePolicy(tenant_id=17)


def test_policy_save_increments_revision_and_round_trips_full_document(repository):
    policy = ModelGovernancePolicy(
        tenant_id=17,
        budgets=(Budget("tenant", "", "day", "calls", 50, 80, True),),
        prices={"chat-a": Price("USD", input=0.4, output=1.2)},
        routes=(Route("chat-a", ("chat-b",), 4, 120, 30),),
    )

    saved = repository.save_policy(policy)

    assert saved.revision == 1
    assert repository.get_policy(17) == saved


def test_policy_save_rejects_stale_revision_without_overwriting(repository):
    first = repository.save_policy(ModelGovernancePolicy(tenant_id=17))
    changed = ModelGovernancePolicy(
        tenant_id=17,
        revision=1,
        budgets=(Budget("tenant", "", "month", "tokens", 20, 70, True),),
    )
    latest = repository.save_policy(changed)

    with pytest.raises(ModelPolicyRevisionConflictError):
        repository.save_policy(first)

    assert latest.revision == 2
    assert repository.get_policy(17) == latest


def test_policy_service_validates_before_persisting(repository):
    service = ModelGovernancePolicyService(repository, ModelInventory())
    invalid = ModelGovernancePolicy(
        tenant_id=17,
        prices={"missing": Price("USD", input=1)},
    )

    with pytest.raises(InvalidModelPolicyError):
        service.save(invalid)

    assert repository.get_policy(17) == ModelGovernancePolicy(tenant_id=17)


def test_policy_service_validates_then_saves(repository):
    service = ModelGovernancePolicyService(repository, ModelInventory())
    policy = ModelGovernancePolicy(
        tenant_id=17,
        routes=(Route("chat-a", ("chat-b",), 3, 60, 20),),
    )

    saved = service.save(policy)

    assert saved.revision == 1
    assert service.policy(17) == saved


def test_daily_counters_upsert_and_sum_day_month_and_currency(repository):
    from rag_agentic.application.model_governance import Budget, BudgetAdmission

    with repository._sessions.begin() as session:
        repository.adjust_daily(
            session, tenant_id=17, day="2026-12-01", currency="USD",
            dimensions={"kb": "kb-1"}, calls=1, tokens=10, micros=100,
        )
        repository.adjust_daily(
            session, tenant_id=17, day="2026-12-08", currency="USD",
            dimensions={"kb": "kb-1"}, calls=1, tokens=20, micros=200,
        )

    attempt = BudgetAdmission(17, "2026-12-08", "chat", "USD", 1, 1)
    with repository._sessions() as session:
        assert repository.spent(session, Budget("tenant", "", "month", "calls", 9, 80, True), attempt) == 2
        assert repository.spent(session, Budget("tenant", "", "month", "tokens", 9, 80, True), attempt) == 30
        assert repository.spent(session, Budget("tenant", "", "month", "USD", 9, 80, True), attempt) == 300
        assert repository.spent(session, Budget("tenant", "", "month", "CNY", 9, 80, True), attempt) == 0


def test_settlement_updates_pending_event_and_counters_once(repository):
    with repository._sessions.begin() as session:
        session.execute(model_usage_events.insert().values(**usage_event()))

    args = {
        "tenant_id": 17,
        "event_id": "event-1",
        "updates": {
            "status": "success", "reason": "completed", "duration_ms": 125,
            "input_tokens": 10, "output_tokens": 20, "total_tokens": 30,
            "cost_micros": 450,
        },
        "day": "2026-12-08",
        "currency": "USD",
        "dimensions": {"model": "chat-a"},
        "token_delta": 30,
        "micros_delta": 450,
    }

    with repository._sessions.begin() as session:
        assert repository.settle_attempt(session, **args) is True

    with repository._sessions.begin() as session:
        assert repository.settle_attempt(session, **args) is False

    with repository._sessions() as session:
        event = session.execute(
            select(model_usage_events).where(model_usage_events.c.id == "event-1")
        ).one()
        counters = session.execute(select(model_usage_days)).all()

    assert event.status == "success"
    assert event.total_tokens == 30
    assert event.cost_micros == 450
    assert len(counters) == 2  # model and tenant scopes
    assert {(row.calls, row.tokens, row.micros) for row in counters} == {(0, 30, 450)}


def test_reservation_serializes_budget_check_counter_and_event(repository):
    from rag_agentic.application.model_governance import Budget

    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=17,
            budgets=(Budget("tenant", "", "day", "calls", 1, 80, True),),
        )
    )
    dimensions = {"model": "chat-a"}
    with repository._sessions.begin() as session:
        accepted, rejection = repository.reserve_attempt(
            session,
            event=usage_event("event-accepted"),
            dimensions=dimensions,
            reserved_tokens=40,
            reserved_micros=500,
        )
    assert rejection is None
    assert accepted["status"] == "pending"
    assert accepted["reserved_tokens"] == 40

    with repository._sessions.begin() as session:
        blocked, rejection = repository.reserve_attempt(
            session,
            event=usage_event("event-blocked"),
            dimensions=dimensions,
            reserved_tokens=40,
            reserved_micros=500,
        )
    assert rejection == "budget"
    assert blocked["status"] == "blocked"
    assert blocked["reason"] == "budget"
    assert blocked["reserved_tokens"] == blocked["reserved_micros"] == 0

    with repository._sessions() as session:
        counters = session.execute(select(model_usage_days)).all()
        events = session.execute(select(model_usage_events)).all()
    assert {(row.calls, row.tokens, row.micros) for row in counters} == {(1, 40, 500)}
    assert {event.status for event in events} == {"pending", "blocked"}
