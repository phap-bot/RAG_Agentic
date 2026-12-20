"""SQL persistence for tenant model governance policies."""

from __future__ import annotations

import json

from sqlalchemy import BigInteger, Column, MetaData, Table, Text, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session, sessionmaker

from rag_agentic.application.model_governance import (
    ModelGovernancePolicy,
    ModelPolicyRevisionConflictError,
)


metadata = MetaData()
model_governance = Table(
    "model_governance",
    metadata,
    Column("tenant_id", BigInteger, primary_key=True, autoincrement=False),
    Column("revision", BigInteger, nullable=False, default=0),
    Column("document", Text, nullable=False, default="{}"),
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


__all__ = [
    "ModelGovernanceRepositoryError",
    "SQLModelGovernancePolicyRepository",
    "metadata",
]
