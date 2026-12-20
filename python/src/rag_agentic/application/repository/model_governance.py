"""SQL persistence for tenant model governance policies."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone

from sqlalchemy import BigInteger, Column, MetaData, String, Table, Text, case, cast, desc, func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.model_governance import (
    BudgetAdmission,
    ModelBudgetExceededError,
    InvalidModelGovernanceFilterError,
    ModelUsageBalance,
    ModelUsageReport,
    ModelUsageTotals,
    ModelGovernancePolicy,
    ModelUnpricedBudgetError,
    ModelPolicyRevisionConflictError,
    authorize_model_usage,
)


metadata = MetaData()
model_governance = Table(
    "model_governance",
    metadata,
    Column("tenant_id", BigInteger, primary_key=True, autoincrement=False),
    Column("revision", BigInteger, nullable=False, default=0),
    Column("document", Text, nullable=False, default="{}"),
)
model_usage_days = Table(
    "model_usage_days",
    metadata,
    Column("tenant_id", BigInteger, primary_key=True),
    Column("scope", String(64), primary_key=True),
    Column("target", String(2048), primary_key=True),
    Column("day", String(10), primary_key=True),
    Column("currency", String(8), primary_key=True),
    Column("calls", BigInteger, nullable=False, default=0),
    Column("tokens", BigInteger, nullable=False, default=0),
    Column("micros", BigInteger, nullable=False, default=0),
)
model_usage_events = Table(
    "model_usage_events",
    metadata,
    Column("id", Text, primary_key=True),
    Column("tenant_id", BigInteger, nullable=False),
    Column("call_id", Text, nullable=False),
    Column("started_ms", BigInteger, nullable=False),
    Column("day", Text, nullable=False),
    Column("duration_ms", BigInteger, nullable=False),
    Column("model_id", Text, nullable=False),
    Column("primary_id", Text, nullable=False),
    Column("model_name", Text, nullable=False),
    Column("provider", Text, nullable=False),
    Column("kind", Text, nullable=False),
    Column("attempt", BigInteger, nullable=False),
    Column("trigger_reason", Text, nullable=False),
    Column("status", Text, nullable=False),
    Column("reason", Text, nullable=False),
    Column("source", Text, nullable=False),
    Column("purpose", Text, nullable=False),
    Column("principal", Text, nullable=False),
    Column("api_key_id", Text, nullable=False),
    Column("channel_id", Text, nullable=False),
    Column("agent_id", Text, nullable=False),
    Column("session_id", Text, nullable=False),
    Column("kb_id", Text, nullable=False),
    Column("document_id", Text, nullable=False),
    Column("data_source_id", Text, nullable=False),
    Column("task_id", Text, nullable=False),
    Column("automation_id", Text, nullable=False),
    Column("quality", Text, nullable=False),
    Column("input_tokens", BigInteger, nullable=False),
    Column("output_tokens", BigInteger, nullable=False),
    Column("total_tokens", BigInteger, nullable=False),
    Column("cache_read", BigInteger, nullable=False),
    Column("cache_write", BigInteger, nullable=False),
    Column("cost_micros", BigInteger, nullable=False),
    Column("audio_ms", BigInteger, nullable=False),
    Column("currency", Text, nullable=False),
    Column("price", Text, nullable=False),
    Column("reserved_tokens", BigInteger, nullable=False),
    Column("reserved_micros", BigInteger, nullable=False),
)
model_circuits = Table(
    "model_circuits",
    metadata,
    Column("tenant_id", BigInteger, primary_key=True, autoincrement=False),
    Column("model_id", Text, primary_key=True),
    Column("failures", BigInteger, nullable=False),
    Column("until_ms", BigInteger, nullable=False),
)


class ModelGovernanceRepositoryError(RuntimeError):
    """A policy document could not be read or committed."""


class SQLModelGovernancePolicyRepository:
    """Persist one revisioned policy row per tenant in the shared SQL database."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def get_policy(self, tenant_id: int) -> ModelGovernancePolicy:
        try:
            with self._sessions() as session:
                row = session.execute(
                    select(model_governance.c.revision, model_governance.c.document).where(
                        model_governance.c.tenant_id == tenant_id
                    )
                ).first()
        except Exception as exc:
            raise ModelGovernanceRepositoryError("read model governance policy") from exc
        if row is None:
            return ModelGovernancePolicy(tenant_id=tenant_id)
        try:
            document = json.loads(row.document)
            policy = ModelGovernancePolicy.from_dict(document)
        except (TypeError, ValueError, KeyError) as exc:
            raise ModelGovernanceRepositoryError("decode model governance policy") from exc
        return ModelGovernancePolicy(
            tenant_id=tenant_id,
            revision=row.revision,
            budgets=policy.budgets,
            prices=policy.prices,
            routes=policy.routes,
        )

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
    ) -> ModelUsageReport:
        """Read Go-compatible grouped totals, recent tenant attempts and balances."""
        group_columns = {
            "model": model_usage_events.c.model_id,
            "source": model_usage_events.c.source,
            "purpose": model_usage_events.c.purpose,
            "principal": model_usage_events.c.principal,
            "agent": model_usage_events.c.agent_id,
            "kb": model_usage_events.c.kb_id,
            "provider": model_usage_events.c.provider,
            "task": model_usage_events.c.task_id,
            "automation": model_usage_events.c.automation_id,
            "channel": model_usage_events.c.channel_id,
            "data_source": model_usage_events.c.data_source_id,
            "document": model_usage_events.c.document_id,
            "session": model_usage_events.c.session_id,
            "api_key": model_usage_events.c.api_key_id,
            "kind": model_usage_events.c.kind,
            "reason": model_usage_events.c.reason,
        }
        if not platform and (tenant_id <= 0 or group not in group_columns):
            raise InvalidModelGovernanceFilterError("invalid model usage grouping")

        try:
            with self._sessions() as session:
                base = select(model_usage_events).where(
                    model_usage_events.c.day >= from_day,
                    model_usage_events.c.day < until_day,
                )
                if platform:
                    group_column = model_usage_events.c.tenant_id
                else:
                    group_column = group_columns[group]
                    base = base.where(model_usage_events.c.tenant_id == tenant_id)
                    if model:
                        base = base.where(model_usage_events.c.model_id == model)

                def summarize(column):
                    filtered = base.subquery()
                    expressions = {
                        "calls": func.sum(case((filtered.c.status != "blocked", 1), else_=0)),
                        "failed": func.sum(case((filtered.c.status.in_(("failed", "cancelled")), 1), else_=0)),
                        "blocked": func.sum(case((filtered.c.status == "blocked", 1), else_=0)),
                        "pending": func.sum(case((filtered.c.status == "pending", 1), else_=0)),
                        "fallbacks": func.sum(case(((filtered.c.primary_id != filtered.c.model_id) & (filtered.c.status != "blocked"), 1), else_=0)),
                        "estimated": func.sum(case((filtered.c.quality == "estimated", 1), else_=0)),
                        "unknown": func.sum(case(((filtered.c.quality == "unknown") & (~filtered.c.status.in_(("blocked", "pending"))), 1), else_=0)),
                        **{
                            name: func.sum(filtered.c[name])
                            for name in (
                                "input_tokens",
                                "output_tokens",
                                "total_tokens",
                                "cache_read",
                                "cache_write",
                                "audio_ms",
                                "cost_micros",
                            )
                        },
                    }
                    statement = (
                        select(
                            cast(filtered.c[column.name], String).label("key"),
                            filtered.c.currency.label("currency"),
                            *(expression.label(name) for name, expression in expressions.items()),
                        )
                        .group_by(filtered.c[column.name], filtered.c.currency)
                        .order_by(desc("calls"), "key", "currency")
                        .limit(500)
                    )
                    rows = session.execute(statement).mappings().all()
                    return tuple(
                        ModelUsageTotals(
                            key=str(row["key"] or ""),
                            currency=str(row["currency"] or ""),
                            **{name: int(row[name] or 0) for name in expressions},
                        )
                        for row in rows
                    )

                daily = summarize(model_usage_events.c.day)
                groups = summarize(group_column)
                recent: tuple[Mapping[str, object], ...] = ()
                balances: tuple[ModelUsageBalance, ...] = ()
                circuits: tuple[Mapping[str, object], ...] = ()
                if not platform:
                    event_rows = session.execute(
                        base.order_by(
                            model_usage_events.c.started_ms.desc(),
                            model_usage_events.c.attempt.desc(),
                        ).limit(100)
                    ).mappings().all()
                    hidden = {"price", "reserved_tokens", "reserved_micros"}
                    recent = tuple(
                        {key: row[key] for key in model_usage_events.c.keys() if key not in hidden}
                        for row in event_rows
                    )
                    policy_row = session.execute(
                        select(model_governance.c.revision, model_governance.c.document).where(
                            model_governance.c.tenant_id == tenant_id
                        )
                    ).first()
                    policy = ModelGovernancePolicy(tenant_id=tenant_id)
                    if policy_row is not None:
                        try:
                            stored = ModelGovernancePolicy.from_dict(json.loads(policy_row.document))
                        except (TypeError, ValueError, KeyError) as exc:
                            raise ModelGovernanceRepositoryError("decode model governance policy") from exc
                        policy = ModelGovernancePolicy(
                            tenant_id=tenant_id,
                            revision=policy_row.revision,
                            budgets=stored.budgets,
                            prices=stored.prices,
                            routes=stored.routes,
                        )
                    today = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc).date().isoformat()
                    balance_values = []
                    for budget in policy.budgets:
                        start_day = today[:8] + "01" if budget.period == "month" else today
                        column_name = budget.metric if budget.metric in {"calls", "tokens"} else "micros"
                        balance_query = select(func.coalesce(func.sum(model_usage_days.c[column_name]), 0)).where(
                            model_usage_days.c.tenant_id == tenant_id,
                            model_usage_days.c.scope == budget.scope,
                            model_usage_days.c.target == budget.target,
                            model_usage_days.c.day >= start_day,
                            model_usage_days.c.day <= today,
                        )
                        if column_name == "micros":
                            balance_query = balance_query.where(model_usage_days.c.currency == budget.metric)
                        used = int(session.execute(balance_query).scalar_one())
                        balance_values.append(
                            ModelUsageBalance(
                                budget,
                                used,
                                float(used) * 100
                                >= float(budget.limit) * budget.warn_percent,
                            )
                        )
                    balances = tuple(balance_values)
                    circuit_rows = session.execute(
                        select(model_circuits.c.model_id, model_circuits.c.failures, model_circuits.c.until_ms)
                        .where(
                            model_circuits.c.tenant_id == tenant_id,
                            model_circuits.c.until_ms > now_ms,
                        )
                    ).mappings().all()
                    circuits = tuple(dict(row) for row in circuit_rows)
        except InvalidModelGovernanceFilterError:
            raise
        except ModelGovernanceRepositoryError:
            raise
        except Exception as exc:
            raise ModelGovernanceRepositoryError("read model governance usage report") from exc
        return ModelUsageReport(tenant_id, from_day, until_day, groups, daily, recent, balances, circuits)

    def save_policy(
        self, policy: ModelGovernancePolicy
    ) -> ModelGovernancePolicy:
        """Atomically compare the supplied revision and replace the document."""
        saved = ModelGovernancePolicy(
            tenant_id=policy.tenant_id,
            revision=policy.revision + 1,
            budgets=policy.budgets,
            prices=dict(policy.prices),
            routes=policy.routes,
        )
        document = json.dumps(saved.to_dict(), ensure_ascii=False, separators=(",", ":"))
        try:
            with self._sessions.begin() as session:
                self._seed_row(session, policy.tenant_id)
                row = session.execute(
                    select(model_governance.c.revision)
                    .where(model_governance.c.tenant_id == policy.tenant_id)
                    .with_for_update()
                ).first()
                if row is None or row.revision != policy.revision:
                    raise ModelPolicyRevisionConflictError(
                        "model policy changed, reload before saving"
                    )
                result = session.execute(
                    update(model_governance)
                    .where(
                        model_governance.c.tenant_id == policy.tenant_id,
                        model_governance.c.revision == policy.revision,
                    )
                    .values(revision=saved.revision, document=document)
                )
                if result.rowcount != 1:
                    raise ModelPolicyRevisionConflictError(
                        "model policy changed, reload before saving"
                    )
        except ModelPolicyRevisionConflictError:
            raise
        except Exception as exc:
            raise ModelGovernanceRepositoryError("save model governance policy") from exc
        return saved

    def _seed_row(self, session: Session, tenant_id: int) -> None:
        values = {"tenant_id": tenant_id, "revision": 0, "document": "{}"}
        bind = session.get_bind()
        if bind.dialect.name == "sqlite":
            statement = sqlite_insert(model_governance).values(**values).on_conflict_do_nothing(
                index_elements=[model_governance.c.tenant_id]
            )
        elif bind.dialect.name == "postgresql":
            statement = postgresql_insert(model_governance).values(**values).on_conflict_do_nothing(
                index_elements=[model_governance.c.tenant_id]
            )
        else:
            raise ModelGovernanceRepositoryError(
                f"unsupported model governance database: {bind.dialect.name}"
            )
        session.execute(statement)

    def spent(self, session: Session, budget, attempt) -> int:
        """Read inclusive UTC daily/monthly usage inside the caller transaction."""
        start_day = attempt.day[:8] + "01" if budget.period == "month" else attempt.day
        column = budget.metric if budget.metric in {"calls", "tokens"} else "micros"
        statement = select(func.coalesce(func.sum(model_usage_days.c[column]), 0)).where(
            model_usage_days.c.tenant_id == attempt.tenant_id,
            model_usage_days.c.scope == budget.scope,
            model_usage_days.c.target == budget.target,
            model_usage_days.c.day >= start_day,
            model_usage_days.c.day <= attempt.day,
        )
        if column == "micros":
            statement = statement.where(model_usage_days.c.currency == budget.metric)
        return int(session.execute(statement).scalar_one())

    def adjust_daily(
        self,
        session: Session,
        *,
        tenant_id: int,
        day: str,
        currency: str,
        dimensions: Mapping[str, str],
        calls: int,
        tokens: int,
        micros: int,
    ) -> None:
        """Add one attempt's reservation or settlement deltas atomically."""
        if calls == 0 and tokens == 0 and micros == 0:
            return
        rows = [
            {
                "tenant_id": tenant_id,
                "scope": scope,
                "target": target,
                "day": day,
                "currency": currency,
                "calls": calls,
                "tokens": tokens,
                "micros": micros,
            }
            for scope, target in {
                **{
                    key: value
                    for key, value in dimensions.items()
                    if key in {"source", "model", "principal", "api_key", "agent", "kb", "channel", "automation", "data_source", "task", "purpose", "kind"}
                },
                "tenant": "",
            }.items()
            if scope == "tenant" or target
        ]
        bind = session.get_bind()
        if bind.dialect.name == "sqlite":
            statement = sqlite_insert(model_usage_days).values(rows)
            excluded = statement.excluded
            statement = statement.on_conflict_do_update(
                index_elements=[
                    model_usage_days.c.tenant_id,
                    model_usage_days.c.scope,
                    model_usage_days.c.target,
                    model_usage_days.c.day,
                    model_usage_days.c.currency,
                ],
                set_={
                    name: model_usage_days.c[name] + getattr(excluded, name)
                    for name in ("calls", "tokens", "micros")
                },
            )
        elif bind.dialect.name == "postgresql":
            statement = postgresql_insert(model_usage_days).values(rows)
            excluded = statement.excluded
            statement = statement.on_conflict_do_update(
                index_elements=[
                    model_usage_days.c.tenant_id,
                    model_usage_days.c.scope,
                    model_usage_days.c.target,
                    model_usage_days.c.day,
                    model_usage_days.c.currency,
                ],
                set_={
                    name: model_usage_days.c[name] + getattr(excluded, name)
                    for name in ("calls", "tokens", "micros")
                },
            )
        else:
            raise ModelGovernanceRepositoryError(
                f"unsupported model governance database: {bind.dialect.name}"
            )
        session.execute(statement)

    def circuit_state(self, session: Session, tenant_id: int, model_id: str) -> tuple[int, int]:
        row = session.execute(
            select(model_circuits.c.failures, model_circuits.c.until_ms).where(
                model_circuits.c.tenant_id == tenant_id,
                model_circuits.c.model_id == model_id,
            )
        ).first()
        return (0, 0) if row is None else (int(row.failures), int(row.until_ms))

    def reserve_attempt(
        self,
        session: Session,
        *,
        event: Mapping[str, object],
        dimensions: Mapping[str, str],
        reserved_tokens: int,
        reserved_micros: int,
        circuit_threshold: int = 0,
        expected_revision: int | None = None,
    ) -> tuple[dict[str, object], str | None]:
        """Authorize, reserve counters, and persist one attempt atomically.

        The caller owns the transaction. Locking the tenant policy row matches
        the Go admission path and serializes concurrent budget checks with
        policy writes and other reservations for that tenant.
        """
        tenant_id = int(event["tenant_id"])
        self._seed_row(session, tenant_id)
        policy_row = session.execute(
            select(model_governance.c.revision, model_governance.c.document)
            .where(model_governance.c.tenant_id == tenant_id)
            .with_for_update()
        ).first()
        if policy_row is None:
            raise ModelGovernanceRepositoryError("lock model governance policy")
        try:
            stored = ModelGovernancePolicy.from_dict(json.loads(policy_row.document))
        except (TypeError, ValueError, KeyError) as exc:
            raise ModelGovernanceRepositoryError("decode model governance policy") from exc
        policy = ModelGovernancePolicy(
            tenant_id=tenant_id,
            revision=policy_row.revision,
            budgets=stored.budgets,
            prices=stored.prices,
            routes=stored.routes,
        )
        if expected_revision is not None and policy.revision != expected_revision:
            raise ModelPolicyRevisionConflictError(
                "model policy changed during chat attempt admission"
            )

        attempt = BudgetAdmission(
            tenant_id=tenant_id,
            day=str(event["day"]),
            kind=str(event["kind"]),
            currency=str(event["currency"]),
            reserved_tokens=reserved_tokens,
            reserved_micros=reserved_micros,
            dimensions=dimensions,
        )
        persisted = dict(event)
        persisted["reserved_tokens"] = reserved_tokens
        persisted["reserved_micros"] = reserved_micros
        rejection: str | None = None
        if circuit_threshold > 0:
            _, until_ms = self.circuit_state(
                session, tenant_id, str(event["model_id"])
            )
            if until_ms > int(event["started_ms"]):
                rejection = "circuit"
        if rejection is None:
            try:
                authorize_model_usage(
                    policy,
                    attempt,
                    lambda budget, current: self.spent(session, budget, current),
                )
            except ModelBudgetExceededError:
                rejection = "budget"
            except ModelUnpricedBudgetError:
                rejection = "unpriced"

        if rejection is not None:
            persisted["status"] = "blocked"
            persisted["reason"] = rejection
            persisted["reserved_tokens"] = 0
            persisted["reserved_micros"] = 0
        else:
            self.adjust_daily(
                session,
                tenant_id=tenant_id,
                day=attempt.day,
                currency=attempt.currency,
                dimensions=dimensions,
                calls=1,
                tokens=reserved_tokens,
                micros=reserved_micros,
            )

        expected = set(model_usage_events.c.keys())
        if set(persisted) != expected:
            raise ValueError("model usage event fields do not match the event schema")
        session.execute(insert(model_usage_events).values(**persisted))
        return persisted, rejection

    def reserve_attempt_atomic(
        self,
        *,
        event: Mapping[str, object],
        dimensions: Mapping[str, str],
        reserved_tokens: int,
        reserved_micros: int,
        circuit_threshold: int = 0,
        expected_revision: int | None = None,
    ) -> tuple[dict[str, object], str | None]:
        """Run admission, reservation and receipt insertion as one transaction."""
        with self._sessions.begin() as session:
            return self.reserve_attempt(
                session,
                event=event,
                dimensions=dimensions,
                reserved_tokens=reserved_tokens,
                reserved_micros=reserved_micros,
                circuit_threshold=circuit_threshold,
                expected_revision=expected_revision,
            )

    def settle_attempt(
        self,
        session: Session,
        *,
        tenant_id: int,
        event_id: str,
        updates: Mapping[str, object],
        day: str,
        currency: str,
        dimensions: Mapping[str, str],
        token_delta: int,
        micros_delta: int,
        started_ms: int | None = None,
        circuit_threshold: int = 0,
        circuit_cooldown: int = 0,
        now_ms: int = 0,
    ) -> bool:
        """Settle one pending receipt and its counter deltas in one transaction.

        The caller owns the transaction so this update and ``adjust_daily``
        commit or roll back together with the admission policy lock.
        """
        allowed = {
            "status", "reason", "duration_ms", "quality", "input_tokens",
            "output_tokens", "total_tokens", "cache_read", "cache_write",
            "cost_micros", "audio_ms",
        }
        if not updates or not updates.keys() <= allowed:
            raise ValueError("invalid model usage settlement fields")
        model_id = dimensions.get("model", "")
        if circuit_threshold > 0 and not model_id:
            raise ValueError("model dimension is required for circuit settlement")
        self._seed_row(session, tenant_id)
        policy_lock = session.execute(
            select(model_governance.c.tenant_id)
            .where(model_governance.c.tenant_id == tenant_id)
            .with_for_update()
        ).first()
        if policy_lock is None:
            raise ModelGovernanceRepositoryError("lock model governance policy")
        result = session.execute(
            update(model_usage_events)
            .where(
                model_usage_events.c.tenant_id == tenant_id,
                model_usage_events.c.id == event_id,
                model_usage_events.c.status == "pending",
            )
            .values(**updates)
        )
        if result.rowcount != 1:
            return False
        self.adjust_daily(
            session,
            tenant_id=tenant_id,
            day=day,
            currency=currency,
            dimensions=dimensions,
            calls=0,
            tokens=token_delta,
            micros=micros_delta,
        )
        reason = str(updates.get("reason", ""))
        successful = updates.get("status") == "success"
        transient = reason in {"timeout", "rate_limit", "server", "transport", "early_eof"}
        if circuit_threshold > 0 and (successful or transient):
            if started_ms is None:
                raise ValueError("started_ms is required for circuit settlement")
            failures, until_ms = self.circuit_state(session, tenant_id, model_id)
            if until_ms <= started_ms:
                if successful:
                    session.execute(
                        model_circuits.delete().where(
                            model_circuits.c.tenant_id == tenant_id,
                            model_circuits.c.model_id == model_id,
                        )
                    )
                else:
                    values = {
                        "tenant_id": tenant_id,
                        "model_id": model_id,
                        "failures": failures + 1,
                        "until_ms": now_ms + circuit_cooldown * 1000
                        if failures + 1 >= circuit_threshold
                        else until_ms,
                    }
                    bind = session.get_bind()
                    if bind.dialect.name == "sqlite":
                        statement = sqlite_insert(model_circuits).values(**values)
                    elif bind.dialect.name == "postgresql":
                        statement = postgresql_insert(model_circuits).values(**values)
                    else:
                        raise ModelGovernanceRepositoryError(
                            f"unsupported model governance database: {bind.dialect.name}"
                        )
                    session.execute(
                        statement.on_conflict_do_update(
                            index_elements=[
                                model_circuits.c.tenant_id,
                                model_circuits.c.model_id,
                            ],
                            set_={
                                "failures": values["failures"],
                                "until_ms": values["until_ms"],
                            },
                        )
                    )
        return True

    def settle_attempt_atomic(
        self,
        *,
        tenant_id: int,
        event_id: str,
        updates: Mapping[str, object],
        day: str,
        currency: str,
        dimensions: Mapping[str, str],
        token_delta: int,
        micros_delta: int,
        started_ms: int | None = None,
        circuit_threshold: int = 0,
        circuit_cooldown: int = 0,
        now_ms: int = 0,
    ) -> bool:
        """Commit receipt settlement, counters and circuit in one transaction."""
        with self._sessions.begin() as session:
            return self.settle_attempt(
                session,
                tenant_id=tenant_id,
                event_id=event_id,
                updates=updates,
                day=day,
                currency=currency,
                dimensions=dimensions,
                token_delta=token_delta,
                micros_delta=micros_delta,
                started_ms=started_ms,
                circuit_threshold=circuit_threshold,
                circuit_cooldown=circuit_cooldown,
                now_ms=now_ms,
            )


__all__ = [
    "ModelGovernanceRepositoryError",
    "SQLModelGovernancePolicyRepository",
    "metadata",
    "model_usage_events",
    "model_usage_days",
    "model_circuits",
]
