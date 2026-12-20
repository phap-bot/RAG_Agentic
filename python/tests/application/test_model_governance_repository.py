import pytest
from datetime import datetime, timezone
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.model_governance import (
    Budget,
    InvalidModelPolicyError,
    InvalidModelGovernanceFilterError,
    ModelGovernancePolicy,
    ModelGovernancePolicyService,
    ModelPolicyRevisionConflictError,
    ModelUsageFilter,
    ModelUsageReportService,
    Price,
    Route,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata,
    model_circuits,
    model_usage_days,
    model_usage_events,
)


@pytest.fixture
def repository():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    yield SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    engine.dispose()


def usage_event(event_id="event-1", started_ms=1_797_724_800_000):
    return {
        "id": event_id, "tenant_id": 17, "call_id": event_id,
        "started_ms": started_ms, "day": "2026-12-08",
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


def test_usage_report_matches_go_grouping_and_keeps_platform_view_aggregate_only(repository):
    from rag_agentic.application.model_governance import Budget

    repository.save_policy(
        ModelGovernancePolicy(
            tenant_id=17,
            budgets=(Budget("tenant", "", "day", "calls", 10, 50, True),),
        )
    )
    first = usage_event("first", 1_796_745_600_000)
    first.update(
        principal="訪客:tenant:user",
        status="success",
        quality="reported",
        input_tokens=9,
        output_tokens=3,
        total_tokens=12,
        cost_micros=100,
        currency="CNY",
    )
    other = usage_event("other", 1_796_745_600_100)
    other.update(
        tenant_id=18,
        principal="other-private-principal",
        total_tokens=91,
        status="success",
        quality="reported",
        currency="CNY",
    )
    blocked = usage_event("blocked", 1_796_745_600_200)
    blocked.update(
        principal="訪客:tenant:user",
        status="blocked",
        reason="budget",
        quality="unknown",
    )
    fallback = usage_event("fallback", 1_796_745_600_300)
    fallback.update(
        model_id="chat-b",
        primary_id="chat-a",
        status="success",
        quality="estimated",
        total_tokens=4,
    )
    with repository._sessions.begin() as session:
        session.execute(model_usage_events.insert(), [first, other, blocked, fallback])
        session.execute(
            model_usage_days.insert().values(
                tenant_id=17,
                scope="tenant",
                target="",
                day="2026-12-08",
                currency="CNY",
                calls=6,
                tokens=16,
                micros=100,
            )
        )
        session.execute(
            model_circuits.insert().values(
                tenant_id=17,
                model_id="chat-a",
                failures=3,
                until_ms=1_796_749_200_000,
            )
        )

    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    reports = ModelUsageReportService(repository, now=lambda: now)
    report = reports.usage(
        17,
        ModelUsageFilter("2026-12-08", "2026-12-09", group="principal", model="chat-a"),
    )
    assert report.tenant_id == 17
    assert report.groups[0].key == "訪客:tenant:user"
    assert report.groups[0].calls == 1
    assert report.groups[0].blocked == 0
    assert report.groups[0].total_tokens == 12
    assert report.groups[1].blocked == 1
    assert report.daily[0].key == "2026-12-08"
    assert report.daily[0].cost_micros == 100
    assert len(report.recent) == 2
    assert report.recent[0]["id"] == "blocked"
    assert "price" not in report.recent[0]
    assert "reserved_tokens" not in report.recent[0]
    assert report.balances[0].used == 6
    assert report.balances[0].alert is True
    assert report.circuits == ({"model_id": "chat-a", "failures": 3, "until_ms": 1_796_749_200_000},)

    platform = reports.platform(ModelUsageFilter("2026-12-08", "2026-12-09", group="principal"))
    assert [item.key for item in platform.groups] == ["17", "17", "18"]
    assert sum(item.total_tokens for item in platform.groups) == 107
    assert platform.recent == ()
    assert platform.balances == ()
    assert platform.circuits == ()
    assert all(item.key != "other-private-principal" for item in platform.groups)


@pytest.mark.parametrize(
    "filters",
    [
        ModelUsageFilter("2026-12-09", "2026-12-08"),
        ModelUsageFilter("2026-01-01", "2026-04-05"),
        ModelUsageFilter("not-a-day", "2026-12-09"),
        ModelUsageFilter("20261208", "2026-12-09"),
    ],
)
def test_usage_report_rejects_invalid_date_window(repository, filters):
    service = ModelUsageReportService(
        repository,
        now=lambda: datetime(2026, 12, 8, tzinfo=timezone.utc),
    )

    with pytest.raises(InvalidModelGovernanceFilterError):
        service.usage(17, filters)


def test_usage_report_rejects_unknown_tenant_group(repository):
    service = ModelUsageReportService(repository)

    with pytest.raises(InvalidModelGovernanceFilterError):
        service.usage(17, ModelUsageFilter(group="tenant_id"))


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

    assert repository.settle_attempt_atomic(**args) is True
    assert repository.settle_attempt_atomic(**args) is False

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
    accepted, rejection = repository.reserve_attempt_atomic(
        event=usage_event("event-accepted"),
        dimensions=dimensions,
        reserved_tokens=40,
        reserved_micros=500,
    )
    assert rejection is None
    assert accepted["status"] == "pending"
    assert accepted["reserved_tokens"] == 40

    blocked, rejection = repository.reserve_attempt_atomic(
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


def test_open_circuit_blocks_new_reservation_without_daily_charge(repository):
    with repository._sessions.begin() as session:
        session.execute(
            model_circuits.insert().values(
                tenant_id=17, model_id="chat-a", failures=2, until_ms=2_000_000
            )
        )
        event, rejection = repository.reserve_attempt(
            session,
            event=usage_event("event-circuit", started_ms=1_900_000),
            dimensions={"model": "chat-a"},
            reserved_tokens=20,
            reserved_micros=100,
            circuit_threshold=2,
        )

    assert rejection == "circuit"
    assert event["status"] == "blocked"
    with repository._sessions() as session:
        assert session.execute(select(model_usage_days)).all() == []
        assert session.execute(select(model_usage_events)).one().reason == "circuit"


def test_transient_failure_opens_circuit_and_stale_success_cannot_close_it(repository):
    with repository._sessions.begin() as session:
        session.execute(model_usage_events.insert().values(**usage_event("event-fail")))
    with repository._sessions.begin() as session:
        assert repository.settle_attempt(
            session,
            tenant_id=17,
            event_id="event-fail",
            updates={"status": "failed", "reason": "timeout"},
            day="2026-12-08",
            currency="USD",
            dimensions={"model": "chat-a"},
            token_delta=0,
            micros_delta=0,
            started_ms=100,
            circuit_threshold=1,
            circuit_cooldown=30,
            now_ms=1_000,
        )

    with repository._sessions.begin() as session:
        session.execute(model_usage_events.insert().values(**usage_event("event-old")))
    with repository._sessions.begin() as session:
        assert repository.settle_attempt(
            session,
            tenant_id=17,
            event_id="event-old",
            updates={"status": "success", "reason": ""},
            day="2026-12-08",
            currency="USD",
            dimensions={"model": "chat-a"},
            token_delta=0,
            micros_delta=0,
            started_ms=999,
            circuit_threshold=1,
            circuit_cooldown=30,
            now_ms=2_000,
        )

    with repository._sessions() as session:
        circuit = session.execute(select(model_circuits)).one()
    assert circuit.failures == 1
    assert circuit.until_ms == 31_000

    with repository._sessions.begin() as session:
        session.execute(model_usage_events.insert().values(**usage_event("event-new")))
    with repository._sessions.begin() as session:
        assert repository.settle_attempt(
            session,
            tenant_id=17,
            event_id="event-new",
            updates={"status": "success", "reason": ""},
            day="2026-12-08",
            currency="USD",
            dimensions={"model": "chat-a"},
            token_delta=0,
            micros_delta=0,
            started_ms=31_000,
            circuit_threshold=1,
            circuit_cooldown=30,
            now_ms=32_000,
        )
    with repository._sessions() as session:
        assert session.execute(select(model_circuits)).all() == []
