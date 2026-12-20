"""Workspace model policy contracts and save-time validation.

This is the domain-validation portion of ``internal/modelgov/policy.go``.
Persistence, revision locking, admission, and reporting remain separate units.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
import math
from typing import Any, Protocol


MODEL_GOVERNANCE_SCOPES = frozenset(
    {
        "tenant",
        "source",
        "model",
        "principal",
        "api_key",
        "agent",
        "kb",
        "channel",
        "automation",
        "data_source",
        "task",
        "purpose",
        "kind",
    }
)
MAX_POLICY_LIMIT = 9_007_199_254_740_991


class InvalidModelPolicyError(ValueError):
    """A policy contains unsupported limits, prices, or failover targets."""


class ModelPolicyRevisionConflictError(RuntimeError):
    """Another writer saved this tenant policy at a newer revision."""


class ModelBudgetExceededError(RuntimeError):
    """A new provider attempt would exceed a blocking workspace budget."""


class ModelUnpricedBudgetError(RuntimeError):
    """A monetary budget applies but this attempt has no currency price."""


class ModelRouteConflictError(RuntimeError):
    """A replay or backup attempt no longer matches its issuing route."""


class ModelCircuitOpenError(RuntimeError):
    """A route circuit rejected another provider attempt."""


class InvalidModelGovernanceFilterError(ValueError):
    """A model usage report filter is unsupported or outside its date range."""


class ModelInventory(Protocol):
    def list_for_tenant(self, tenant_id: int) -> list[Mapping[str, Any]]: ...


class ModelGovernancePolicyRepository(Protocol):
    def get_policy(self, tenant_id: int) -> ModelGovernancePolicy: ...

    def save_policy(self, policy: ModelGovernancePolicy) -> ModelGovernancePolicy: ...


@dataclass(frozen=True, slots=True)
class Budget:
    """A call, token, or currency limit applied to one workspace dimension."""

    scope: str
    target: str
    period: str
    metric: str
    limit: int
    warn_percent: int
    block: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "target": self.target,
            "period": self.period,
            "metric": self.metric,
            "limit": self.limit,
            "warn_percent": self.warn_percent,
            "block": self.block,
        }


@dataclass(frozen=True, slots=True)
class Price:
    """Currency units per million tokens, or a flat fee per call."""

    currency: str
    input: float = 0.0
    output: float = 0.0
    cache_read: float = 0.0
    cache_write: float = 0.0
    per_call: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
            "per_call": self.per_call,
        }

    def cost_micros(self, usage: ModelUsageEstimate, *, reserve: bool = False) -> int:
        """Price token usage in integer millionths, matching Go's ledger math."""
        if self.per_call > 0:
            return math.ceil(self.per_call * 1_000_000)
        input_rate = self.input
        read_rate = self.cache_read or input_rate
        write_rate = self.cache_write or input_rate
        if reserve:
            input_rate = max(input_rate, read_rate, write_rate)
        bill = (
            (usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens)
            * input_rate
            + usage.cache_read_tokens * read_rate
            + usage.cache_write_tokens * write_rate
            + usage.output_tokens * self.output
            + (usage.total_tokens - usage.input_tokens - usage.output_tokens)
            * max(input_rate, self.output)
        )
        return math.ceil(bill)


@dataclass(frozen=True, slots=True)
class ModelUsageEstimate:
    """Token counts used to reserve or settle one provider attempt."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


@dataclass(frozen=True, slots=True)
class BudgetAdmission:
    """Reserved attempt dimensions and amounts checked before provider I/O."""

    tenant_id: int
    day: str
    kind: str
    currency: str
    reserved_tokens: int
    reserved_micros: int
    dimensions: Mapping[str, str] = field(default_factory=dict)


def authorize_model_usage(
    policy: ModelGovernancePolicy,
    attempt: BudgetAdmission,
    spent: Any,
) -> None:
    """Reject attempts violating any matching blocking budget.

    ``spent`` receives (budget, attempt) and must read counters in the same
    transaction that will write the reservation.
    """
    dimensions = {
        **{key: value for key, value in attempt.dimensions.items() if key in MODEL_GOVERNANCE_SCOPES},
        "tenant": "",
    }
    for budget in policy.budgets:
        if not budget.block or dimensions.get(budget.scope, "") != budget.target:
            continue
        if budget.metric == "tokens":
            if attempt.kind == "asr":
                continue
            amount = attempt.reserved_tokens
        elif budget.metric == "calls":
            amount = 1
        else:
            if not attempt.currency:
                raise ModelUnpricedBudgetError("model price unavailable for enforced budget")
            if attempt.currency != budget.metric:
                continue
            amount = attempt.reserved_micros
        used = spent(budget, attempt)
        if used >= budget.limit or amount > budget.limit - used:
            raise ModelBudgetExceededError("model budget exceeded")


@dataclass(frozen=True, slots=True)
class Route:
    """Ordered chat backups and circuit-breaker timing configuration."""

    primary: str
    backups: tuple[str, ...]
    threshold: int
    cooldown: int
    timeout: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary": self.primary,
            "backups": list(self.backups),
            "threshold": self.threshold,
            "cooldown": self.cooldown,
            "timeout": self.timeout,
        }


@dataclass(frozen=True, slots=True)
class ChatRouteSequence:
    """Ordered backup state for one chat call, matching Go's sequence value."""

    primary: str
    backups: tuple[str, ...]
    revision: int
    step: int = 0
    attempt: int = 0
    call_id: str = ""
    reason: str = ""


def select_chat_route(
    policy: ModelGovernancePolicy,
    primary_model_id: str,
    *,
    source: str,
    fixed_model: bool = False,
) -> Route | None:
    """Return the configured route only for eligible non-shared chat calls."""
    if source == "shared" or fixed_model:
        return None
    return next(
        (route for route in policy.routes if route.primary == primary_model_id),
        None,
    )


def pin_chat_backup(
    policy: ModelGovernancePolicy,
    *,
    primary_model_id: str,
    replay_model_key: str,
    fixed_model: bool = False,
    shared_model: bool = False,
) -> ChatRouteSequence:
    """Pin a tool continuation to its route backup and truncate later hops."""
    _, separator, model_id = replay_model_key.partition(":")
    if not separator or not model_id or fixed_model or shared_model:
        raise ModelRouteConflictError("model route changed")
    route = next(
        (item for item in policy.routes if item.primary == primary_model_id),
        None,
    )
    if route is None:
        raise ModelRouteConflictError("model route changed")
    try:
        index = route.backups.index(model_id)
    except ValueError as exc:
        raise ModelRouteConflictError("model route changed") from exc
    return ChatRouteSequence(
        primary=route.primary,
        backups=route.backups[: index + 1],
        revision=policy.revision,
        step=index + 1,
        reason="continuation",
    )


def validate_chat_backup_attempt(
    policy: ModelGovernancePolicy,
    sequence: ChatRouteSequence,
    model_id: str,
) -> None:
    """Recheck route revision and exact backup position before each admission."""
    if sequence.step == 0 or sequence.primary == model_id:
        return
    route = next(
        (item for item in policy.routes if item.primary == sequence.primary),
        None,
    )
    if (
        policy.revision != sequence.revision
        or route is None
        or len(route.backups) < sequence.step
        or route.backups[sequence.step - 1] != model_id
    ):
        raise ModelRouteConflictError("model route changed")


def can_retry_chat_route(
    reason: str,
    *,
    opaque_provider_state: bool,
    remaining_backups: int,
    cancelled: bool = False,
) -> bool:
    """Match Go's safe failover gate for one uncommitted chat attempt."""
    return (
        not cancelled
        and not opaque_provider_state
        and remaining_backups > 0
        and reason
        in {"timeout", "rate_limit", "server", "transport", "early_eof", "circuit"}
    )


def chat_model_fits_context(
    input_tokens: int,
    output_tokens: int,
    *,
    context_window: int,
    max_output_tokens: int,
) -> bool:
    """Match Go's independent context-window and output-limit checks."""
    return (context_window <= 0 or input_tokens <= context_window - output_tokens) and (
        max_output_tokens <= 0 or output_tokens <= max_output_tokens
    )


@dataclass(frozen=True, slots=True)
class ModelGovernancePolicy:
    """Complete workspace policy document at one optimistic revision."""

    tenant_id: int
    revision: int = 0
    budgets: tuple[Budget, ...] = ()
    prices: Mapping[str, Price] = field(default_factory=dict)
    routes: tuple[Route, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return the Go-compatible JSON field names and array values."""
        return {
            "tenant_id": self.tenant_id,
            "revision": self.revision,
            "budgets": [item.to_dict() for item in self.budgets],
            "prices": {model_id: price.to_dict() for model_id, price in self.prices.items()},
            "routes": [item.to_dict() for item in self.routes],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelGovernancePolicy:
        """Decode the persisted Go-compatible policy document."""
        return cls(
            tenant_id=value.get("tenant_id", 0),
            revision=value.get("revision", 0),
            budgets=tuple(Budget(**item) for item in value.get("budgets") or ()),
            prices={
                model_id: Price(**item)
                for model_id, item in (value.get("prices") or {}).items()
            },
            routes=tuple(
                Route(
                    primary=item["primary"],
                    backups=tuple(item.get("backups", ())),
                    threshold=item["threshold"],
                    cooldown=item["cooldown"],
                    timeout=item["timeout"],
                )
                for item in (value.get("routes") or ())
            ),
        )


class ModelGovernancePolicyService:
    """Validate and save workspace policy documents with revision checks."""

    def __init__(
        self,
        repository: ModelGovernancePolicyRepository,
        inventory: ModelInventory,
    ) -> None:
        self._repository = repository
        self._inventory = inventory

    def policy(self, tenant_id: int) -> ModelGovernancePolicy:
        return self._repository.get_policy(tenant_id)

    def save(self, policy: ModelGovernancePolicy) -> ModelGovernancePolicy:
        validate_model_governance_policy(policy, self._inventory)
        return self._repository.save_policy(policy)


@dataclass(frozen=True, slots=True)
class ModelUsageFilter:
    from_day: str = ""
    until_day: str = ""
    group: str = ""
    model: str = ""


@dataclass(frozen=True, slots=True)
class ModelUsageTotals:
    key: str
    currency: str
    calls: int = 0
    failed: int = 0
    blocked: int = 0
    pending: int = 0
    fallbacks: int = 0
    estimated: int = 0
    unknown: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0
    audio_ms: int = 0
    cost_micros: int = 0


@dataclass(frozen=True, slots=True)
class ModelUsageBalance:
    budget: Budget
    used: int
    alert: bool


@dataclass(frozen=True, slots=True)
class ModelUsageReport:
    tenant_id: int
    from_day: str
    until_day: str
    groups: tuple[ModelUsageTotals, ...] = ()
    daily: tuple[ModelUsageTotals, ...] = ()
    recent: tuple[Mapping[str, Any], ...] = ()
    balances: tuple[ModelUsageBalance, ...] = ()
    circuits: tuple[Mapping[str, Any], ...] = ()


class ModelUsageReportRepository(Protocol):
    def usage_report(
        self,
        tenant_id: int,
        from_day: str,
        until_day: str,
        group: str,
        model: str,
        *,
        platform: bool = False,
        now_ms: int,
    ) -> ModelUsageReport: ...


class ModelUsageReportService:
    """Validate UTC report windows and return tenant or platform usage totals."""

    def __init__(self, repository: ModelUsageReportRepository, *, now=None) -> None:
        self._repository = repository
        self._now = now or (lambda: datetime.now(timezone.utc))

    def usage(self, tenant_id: int, filters: ModelUsageFilter = ModelUsageFilter()) -> ModelUsageReport:
        return self._report(tenant_id, filters, platform=False)

    def platform(self, filters: ModelUsageFilter = ModelUsageFilter()) -> ModelUsageReport:
        return self._report(0, filters, platform=True)

    def _report(
        self, tenant_id: int, filters: ModelUsageFilter, *, platform: bool
    ) -> ModelUsageReport:
        now = self._now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        today = now.astimezone(timezone.utc).date()
        until = filters.until_day or (today + timedelta(days=1)).isoformat()
        try:
            until_date = date.fromisoformat(until)
            if until_date.isoformat() != until:
                raise ValueError("until date must use YYYY-MM-DD")
            from_day = filters.from_day or (until_date - timedelta(days=30)).isoformat()
            from_date = date.fromisoformat(from_day)
            if from_date.isoformat() != from_day:
                raise ValueError("from date must use YYYY-MM-DD")
        except (ValueError, OverflowError) as exc:
            raise InvalidModelGovernanceFilterError("invalid model usage date range") from exc
        if (
            not from_date < until_date
            or (until_date - from_date).days > 93
            or (not platform and tenant_id <= 0)
        ):
            raise InvalidModelGovernanceFilterError("invalid model usage date range")
        group = filters.group or "model"
        now_ms = int(now.timestamp() * 1000)
        return self._repository.usage_report(
            tenant_id,
            from_day,
            until,
            group,
            filters.model,
            platform=platform,
            now_ms=now_ms,
        )


def validate_model_governance_policy(
    policy: ModelGovernancePolicy, inventory: ModelInventory
) -> None:
    """Validate policy shape and tenant-visible model targets before saving.

    The inventory is only read when a price or route references a model, as in
    Go's ``Service.validate``. Inventory failures propagate to the caller.
    """
    if (
        policy.tenant_id <= 0
        or policy.revision < 0
        or len(policy.budgets) > 128
        or len(policy.routes) > 64
        or len(policy.prices) > 256
    ):
        raise InvalidModelPolicyError("invalid model policy")

    for budget in policy.budgets:
        target_bytes = len(budget.target.encode("utf-8"))
        if (
            budget.scope not in MODEL_GOVERNANCE_SCOPES
            or (budget.scope == "tenant") != (budget.target == "")
            or target_bytes > 2048
            or budget.target.strip() != budget.target
            or "\x00" in budget.target
            or budget.period not in {"day", "month"}
            or budget.metric not in {"calls", "tokens", "USD", "CNY"}
            or not 1 <= budget.limit <= MAX_POLICY_LIMIT
            or not 1 <= budget.warn_percent <= 100
        ):
            raise InvalidModelPolicyError(
                "invalid model policy: check scope, target, period, metric and limit"
            )

    if not policy.prices and not policy.routes:
        return

    active: dict[str, str] = {}
    for model in inventory.list_for_tenant(policy.tenant_id):
        if model.get("status") == "active":
            model_id = model.get("id")
            if model_id:
                active[str(model_id)] = str(model.get("type") or "")

    for model_id, price in policy.prices.items():
        if not active.get(model_id):
            raise InvalidModelPolicyError("invalid model policy")
        if price.currency not in {"USD", "CNY"}:
            raise InvalidModelPolicyError("invalid model policy")
        values = (price.input, price.output, price.cache_read, price.cache_write, price.per_call)
        if any(value < 0 or value > 1e6 or math.isnan(value) for value in values):
            raise InvalidModelPolicyError("invalid model policy")
        if price.per_call > 0 and sum(values[:4]) > 0:
            raise InvalidModelPolicyError("invalid model policy")
        if active[model_id] == "ASR" and price.per_call == 0:
            raise InvalidModelPolicyError("invalid model policy")

    seen_primaries: set[str] = set()
    for route in policy.routes:
        if (
            route.primary in seen_primaries
            or not 1 <= len(route.backups) <= 5
            or not 1 <= route.threshold <= 100
            or not 1 <= route.cooldown <= 86_400
            or not 1 <= route.timeout <= 600
        ):
            raise InvalidModelPolicyError(
                "invalid model policy: select distinct active chat models in this workspace"
            )
        seen_primaries.add(route.primary)
        local_ids: set[str] = set()
        for model_id in (route.primary, *route.backups):
            if model_id in local_ids or active.get(model_id) != "KnowledgeQA":
                raise InvalidModelPolicyError(
                    "invalid model policy: select distinct active chat models in this workspace"
                )
            local_ids.add(model_id)


__all__ = [
    "Budget",
    "ChatRouteSequence",
    "InvalidModelPolicyError",
    "InvalidModelGovernanceFilterError",
    "MAX_POLICY_LIMIT",
    "MODEL_GOVERNANCE_SCOPES",
    "ModelGovernancePolicy",
    "ModelInventory",
    "ModelRouteConflictError",
    "ModelUsageBalance",
    "ModelUsageFilter",
    "ModelUsageReport",
    "ModelUsageReportService",
    "ModelUsageTotals",
    "Price",
    "Route",
    "can_retry_chat_route",
    "chat_model_fits_context",
    "pin_chat_backup",
    "select_chat_route",
    "validate_chat_backup_attempt",
    "validate_model_governance_policy",
]
