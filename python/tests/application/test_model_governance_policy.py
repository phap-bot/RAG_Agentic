import math

import pytest

from rag_agentic.application.model_governance import (
    Budget,
    BudgetAdmission,
    ChatRouteSequence,
    InvalidModelPolicyError,
    ModelBudgetExceededError,
    ModelGovernancePolicy,
    ModelRouteConflictError,
    ModelUnpricedBudgetError,
    Price,
    Route,
    authorize_model_usage,
    can_retry_chat_route,
    chat_model_fits_context,
    pin_chat_backup,
    select_chat_route,
    validate_chat_backup_attempt,
    validate_model_governance_policy,
)


class ModelInventory:
    def __init__(self, models):
        self.models = models
        self.calls = 0

    def list_for_tenant(self, tenant_id):
        assert tenant_id == 7
        self.calls += 1
        return [
            model
            for model in self.models
            if model.get("tenant_id") == tenant_id or model.get("is_builtin")
        ]


def _models():
    return ModelInventory(
        [
            {"id": "chat-a", "tenant_id": 7, "type": "KnowledgeQA", "status": "active"},
            {"id": "chat-b", "tenant_id": 7, "type": "KnowledgeQA", "status": "active"},
            {"id": "asr-a", "tenant_id": 7, "type": "ASR", "status": "active"},
            {"id": "custom-type", "tenant_id": 7, "type": "Custom", "status": "active"},
            {"id": "inactive", "tenant_id": 7, "type": "KnowledgeQA", "status": "downloading"},
            {"id": "other-tenant", "tenant_id": 8, "type": "KnowledgeQA", "status": "active"},
        ]
    )


def test_policy_validation_accepts_active_prices_routes_and_budget_dimensions():
    inventory = _models()
    policy = ModelGovernancePolicy(
        tenant_id=7,
        budgets=(
            Budget("tenant", "", "month", "USD", 1_000_000, 80, True),
            Budget("principal", "api_user:42", "day", "calls", 100, 50, False),
        ),
        prices={"chat-a": Price("USD", input=0.4, output=1.2, cache_read=0.1)},
        routes=(Route("chat-a", ("chat-b",), 3, 60, 30),),
    )

    validate_model_governance_policy(policy, inventory)

    assert inventory.calls == 1


def test_policy_validation_allows_prices_for_other_active_model_types():
    validate_model_governance_policy(
        ModelGovernancePolicy(tenant_id=7, prices={"custom-type": Price("CNY", per_call=0.1)}),
        _models(),
    )


def test_budget_only_policy_does_not_load_model_inventory():
    inventory = _models()
    policy = ModelGovernancePolicy(
        tenant_id=7,
        budgets=(Budget("kind", "embedding", "day", "tokens", 500, 80, True),),
    )

    validate_model_governance_policy(policy, inventory)

    assert inventory.calls == 0


@pytest.mark.parametrize(
    "budget",
    [
        Budget("unknown", "x", "day", "calls", 1, 80, True),
        Budget("tenant", "tenant-7", "day", "calls", 1, 80, True),
        Budget("source", "", "day", "calls", 1, 80, True),
        Budget("source", " padded ", "day", "calls", 1, 80, True),
        Budget("source", "bad\x00target", "day", "calls", 1, 80, True),
        Budget("source", "x" * 2049, "day", "calls", 1, 80, True),
        Budget("source", "🙂" * 513, "day", "calls", 1, 80, True),
        Budget("source", "x", "week", "calls", 1, 80, True),
        Budget("source", "x", "day", "EUR", 1, 80, True),
        Budget("source", "x", "day", "calls", 0, 80, True),
        Budget("source", "x", "day", "calls", 1, 0, True),
        Budget("source", "x", "day", "calls", 1, 101, True),
    ],
)
def test_policy_validation_rejects_invalid_budgets(budget):
    with pytest.raises(InvalidModelPolicyError):
        validate_model_governance_policy(
            ModelGovernancePolicy(tenant_id=7, budgets=(budget,)), _models()
        )


@pytest.mark.parametrize(
    "price",
    [
        Price("EUR", input=1),
        Price("USD", input=-0.01),
        Price("USD", input=1_000_001),
        Price("USD", input=math.nan),
        Price("USD", input=1, per_call=0.01),
    ],
)
def test_policy_validation_rejects_invalid_prices(price):
    with pytest.raises(InvalidModelPolicyError):
        validate_model_governance_policy(
            ModelGovernancePolicy(tenant_id=7, prices={"chat-a": price}), _models()
        )


def test_policy_validation_requires_flat_price_for_asr():
    with pytest.raises(InvalidModelPolicyError):
        validate_model_governance_policy(
            ModelGovernancePolicy(tenant_id=7, prices={"asr-a": Price("USD", input=1)}),
            _models(),
        )


@pytest.mark.parametrize(
    "route",
    [
        Route("chat-a", (), 3, 60, 30),
        Route("chat-a", ("chat-b",) * 6, 3, 60, 30),
        Route("chat-a", ("chat-a",), 3, 60, 30),
        Route("chat-a", ("chat-b",), 0, 60, 30),
        Route("chat-a", ("chat-b",), 3, 0, 30),
        Route("chat-a", ("chat-b",), 3, 60, 0),
        Route("inactive", ("chat-b",), 3, 60, 30),
        Route("chat-a", ("inactive",), 3, 60, 30),
        Route("chat-a", ("other-tenant",), 3, 60, 30),
    ],
)
def test_policy_validation_rejects_invalid_routes(route):
    with pytest.raises(InvalidModelPolicyError):
        validate_model_governance_policy(
            ModelGovernancePolicy(tenant_id=7, routes=(route,)), _models()
        )


def test_policy_validation_rejects_invalid_envelope_and_collection_sizes():
    for policy in (
        ModelGovernancePolicy(tenant_id=0),
        ModelGovernancePolicy(tenant_id=7, revision=-1),
        ModelGovernancePolicy(tenant_id=7, budgets=(Budget("tenant", "", "day", "calls", 1, 80, True),) * 129),
        ModelGovernancePolicy(tenant_id=7, routes=(Route("a", ("b",), 1, 1, 1),) * 65),
        ModelGovernancePolicy(tenant_id=7, prices={str(i): Price("USD") for i in range(257)}),
    ):
        with pytest.raises(InvalidModelPolicyError):
            validate_model_governance_policy(policy, _models())


def test_budget_admission_checks_matching_calls_tokens_and_currency():
    policy = ModelGovernancePolicy(
        tenant_id=7,
        budgets=(
            Budget("tenant", "", "day", "calls", 2, 80, True),
            Budget("kb", "kb-1", "day", "tokens", 100, 80, True),
            Budget("tenant", "", "day", "USD", 500, 80, True),
        ),
    )
    attempt = BudgetAdmission(
        7, "2026-12-08", "chat", "USD", 40, 100,
        {"kb": "kb-1", "source": "chat"},
    )

    authorize_model_usage(policy, attempt, lambda _budget, _attempt: 0)

    with pytest.raises(ModelBudgetExceededError):
        authorize_model_usage(policy, attempt, lambda _budget, _attempt: 2)
    with pytest.raises(ModelBudgetExceededError):
        authorize_model_usage(
            policy, attempt, lambda budget, _attempt: 100 if budget.metric == "tokens" else 0
        )


def test_budget_admission_rejects_unpriced_currency_and_skips_asr_tokens():
    policy = ModelGovernancePolicy(
        tenant_id=7,
        budgets=(
            Budget("tenant", "", "day", "CNY", 10, 80, True),
            Budget("tenant", "", "day", "tokens", 1, 80, True),
        ),
    )
    unpriced = BudgetAdmission(7, "2026-12-08", "chat", "", 100, 100)
    with pytest.raises(ModelUnpricedBudgetError):
        authorize_model_usage(policy, unpriced, lambda _budget, _attempt: 0)

    asr = BudgetAdmission(7, "2026-12-08", "asr", "USD", 100, 0)
    authorize_model_usage(
        ModelGovernancePolicy(tenant_id=7, budgets=(policy.budgets[1],)),
        asr,
        lambda _budget, _attempt: 100,
    )


def test_route_selection_excludes_shared_and_fixed_calls():
    route = Route("chat-a", ("chat-b", "chat-c"), 2, 30, 10)
    policy = ModelGovernancePolicy(tenant_id=7, revision=4, routes=(route,))

    assert select_chat_route(policy, "chat-a", source="chat") == route
    assert select_chat_route(policy, "chat-a", source="shared") is None
    assert select_chat_route(policy, "chat-a", source="chat", fixed_model=True) is None


def test_replay_pins_backup_and_rechecks_revision_and_position():
    route = Route("chat-a", ("chat-b", "chat-c"), 2, 30, 10)
    policy = ModelGovernancePolicy(tenant_id=7, revision=4, routes=(route,))
    sequence = pin_chat_backup(
        policy,
        primary_model_id="chat-a",
        replay_model_key="signed-destination:chat-c",
    )

    assert sequence == ChatRouteSequence(
        "chat-a", ("chat-b", "chat-c"), 4, step=2, reason="continuation"
    )
    validate_chat_backup_attempt(policy, sequence, "chat-c")
    with pytest.raises(ModelRouteConflictError):
        validate_chat_backup_attempt(
            ModelGovernancePolicy(tenant_id=7, revision=5, routes=(route,)),
            sequence,
            "chat-c",
        )
    with pytest.raises(ModelRouteConflictError):
        pin_chat_backup(
            policy,
            primary_model_id="chat-a",
            replay_model_key="signed-destination:chat-z",
        )


@pytest.mark.parametrize(
    ("reason", "opaque", "remaining", "cancelled", "expected"),
    [
        ("timeout", False, 1, False, True),
        ("circuit", False, 1, False, True),
        ("server", True, 1, False, False),
        ("server", False, 0, False, False),
        ("server", False, 1, True, False),
        ("http", False, 1, False, False),
    ],
)
def test_chat_failover_gate_matches_transient_and_replay_rules(
    reason, opaque, remaining, cancelled, expected
):
    assert can_retry_chat_route(
        reason,
        opaque_provider_state=opaque,
        remaining_backups=remaining,
        cancelled=cancelled,
    ) is expected


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens", "window", "max_output", "expected"),
    [
        (100, 50, 200, 100, True),
        (151, 50, 200, 100, False),
        (100, 101, 0, 100, False),
        (100, 50, 0, 0, True),
    ],
)
def test_chat_backup_capacity_matches_context_and_completion_limits(
    input_tokens, output_tokens, window, max_output, expected
):
    assert chat_model_fits_context(
        input_tokens,
        output_tokens,
        context_window=window,
        max_output_tokens=max_output,
    ) is expected
