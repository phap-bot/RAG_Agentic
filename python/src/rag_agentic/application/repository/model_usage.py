"""Tenant-scoped reader for model references in KBs, agents and memory."""

from __future__ import annotations

import json
from collections.abc import Mapping

from sqlalchemy import MetaData, Table, Column, Integer, String, DateTime, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.types import JSON

from rag_agentic.models.model_usage import (
    ASR_MODEL,
    AUTO_TAG_MODEL,
    CHAT_MODEL,
    EMBEDDING_MODEL,
    FOLLOW_UP_MODEL,
    IMAGE_PROCESSING_MODEL,
    MODEL_USAGE_LIST_LIMIT,
    ModelUsageResource,
    QUERY_UNDERSTAND_MODEL,
    RERANK_MODEL,
    QUESTION_MODEL,
    SUMMARY_MODEL,
    VLM_MODEL,
    WIKI_SYNTHESIS_MODEL,
)

metadata = MetaData()
_json = JSON().with_variant(JSONB(), "postgresql")

knowledge_bases = Table(
    "knowledge_bases",
    metadata,
    Column("id", String(36)),
    Column("tenant_id", Integer),
    Column("name", String(255)),
    Column("embedding_model_id", String(64)),
    Column("summary_model_id", String(64)),
    Column("image_processing_config", _json),
    Column("vlm_config", _json),
    Column("asr_config", _json),
    Column("wiki_config", _json),
    Column("auto_tag_config", _json),
    Column("question_generation_config", _json),
    Column("deleted_at", DateTime(timezone=True)),
)
custom_agents = Table(
    "custom_agents",
    metadata,
    Column("id", String(36)),
    Column("tenant_id", Integer),
    Column("name", String(255)),
    Column("config", _json),
    Column("deleted_at", DateTime(timezone=True)),
)
tenants = Table(
    "tenants",
    metadata,
    Column("id", Integer, primary_key=True),
    Column("memory_config", _json),
)


class ModelUsageRepositoryError(RuntimeError):
    """A model-reference lookup failed; deletion must remain blocked."""


class SQLModelUsageRepository:
    """Read model references without loading sensitive configuration fields."""

    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self._sessions = sessions

    def count_knowledge_bases(self, tenant_id: int, model_id: str) -> int:
        where, params = _knowledge_base_predicate(model_id, self._dialect())
        statement = text(
            f"SELECT count(*) FROM knowledge_bases WHERE tenant_id = :tenant_id "
            f"AND deleted_at IS NULL AND ({where})"
        )
        return self._count(
            statement,
            {"tenant_id": tenant_id, **params},
            "count knowledge base model usage",
        )

    def list_knowledge_bases(
        self, tenant_id: int, model_id: str
    ) -> list[ModelUsageResource]:
        where, params = _knowledge_base_predicate(model_id, self._dialect())
        statement = text(
            "SELECT id, name, embedding_model_id, summary_model_id, "
            "image_processing_config, vlm_config, asr_config, wiki_config, "
            "auto_tag_config, question_generation_config FROM knowledge_bases "
            "WHERE tenant_id = :tenant_id AND deleted_at IS NULL "
            f"AND ({where}) ORDER BY name ASC, id ASC LIMIT {MODEL_USAGE_LIST_LIMIT}"
        )
        rows = self._all(
            statement,
            {"tenant_id": tenant_id, **params},
            "list knowledge base model usage",
        )
        return [
            ModelUsageResource(
                id=str(row["id"]),
                name=row["name"] or "",
                bindings=tuple(_knowledge_base_bindings(row, model_id)),
            )
            for row in rows
            if _knowledge_base_bindings(row, model_id)
        ]

    def count_agents(self, tenant_id: int, model_id: str) -> int:
        where, params = _agent_predicate(model_id, self._dialect())
        statement = text(
            f"SELECT count(*) FROM custom_agents WHERE tenant_id = :tenant_id "
            f"AND deleted_at IS NULL AND ({where})"
        )
        return self._count(
            statement, {"tenant_id": tenant_id, **params}, "count agent model usage"
        )

    def list_agents(self, tenant_id: int, model_id: str) -> list[ModelUsageResource]:
        where, params = _agent_predicate(model_id, self._dialect())
        statement = text(
            "SELECT id, name, config FROM custom_agents WHERE tenant_id = :tenant_id "
            "AND deleted_at IS NULL "
            f"AND ({where}) ORDER BY name ASC, id ASC LIMIT {MODEL_USAGE_LIST_LIMIT}"
        )
        rows = self._all(
            statement, {"tenant_id": tenant_id, **params}, "list agent model usage"
        )
        result = []
        for row in rows:
            bindings = _agent_bindings(_json_object(row["config"]), model_id)
            if bindings:
                result.append(
                    ModelUsageResource(
                        str(row["id"]), row["name"] or "", tuple(bindings)
                    )
                )
        return result

    def get_memory_config(self, tenant_id: int) -> Mapping[str, object] | None:
        try:
            with self._sessions() as session:
                value = session.execute(
                    select(tenants.c.memory_config).where(tenants.c.id == tenant_id)
                ).scalar_one_or_none()
        except Exception as exc:
            raise ModelUsageRepositoryError("get tenant memory model usage") from exc
        if value is None:
            return None
        parsed = _json_object(value)
        return parsed

    def _dialect(self) -> str:
        bind = self._sessions.kw.get("bind")
        if bind is None:
            return "sqlite"
        return bind.dialect.name

    def _count(self, statement, params, operation: str) -> int:
        try:
            with self._sessions() as session:
                return int(session.execute(statement, params).scalar_one())
        except Exception as exc:
            raise ModelUsageRepositoryError(operation) from exc

    def _all(self, statement, params, operation: str):
        try:
            with self._sessions() as session:
                return session.execute(statement, params).mappings().all()
        except Exception as exc:
            raise ModelUsageRepositoryError(operation) from exc


def _knowledge_base_predicate(
    model_id: str, dialect: str
) -> tuple[str, dict[str, str]]:
    scalar = "embedding_model_id = :model_id OR summary_model_id = :model_id"
    paths = (
        ("image_processing_config", "model_id"),
        ("vlm_config", "model_id"),
        ("asr_config", "model_id"),
        ("wiki_config", "synthesis_model_id"),
        ("auto_tag_config", "model_id"),
        ("question_generation_config", "model_id"),
    )
    if dialect == "postgresql":
        json_predicates = [f"{column}->>'{path}' = :model_id" for column, path in paths]
    else:
        json_predicates = [
            f"json_extract({column}, '$.{path}') = :model_id" for column, path in paths
        ]
    return " OR ".join([scalar, *json_predicates]), {"model_id": model_id}


def _agent_predicate(model_id: str, dialect: str) -> tuple[str, dict[str, str]]:
    paths = (
        "model_id",
        "rerank_model_id",
        "vlm_model_id",
        "asr_model_id",
        "query_understand_model_id",
    )
    if dialect == "postgresql":
        predicates = [f"config->>'{path}' = :model_id" for path in paths]
        predicates.append(
            "config->'question_suggestions'->'follow_ups'->>'model_id' = :model_id"
        )
    else:
        predicates = [f"json_extract(config, '$.{path}') = :model_id" for path in paths]
        predicates.append(
            "json_extract(config, '$.question_suggestions.follow_ups.model_id') = :model_id"
        )
    return " OR ".join(predicates), {"model_id": model_id}


def _json_object(value: object) -> dict[str, object]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    return dict(value) if isinstance(value, Mapping) else {}


def _knowledge_base_bindings(row: Mapping[str, object], model_id: str) -> list[str]:
    bindings = []
    if row["embedding_model_id"] == model_id:
        bindings.append(EMBEDDING_MODEL)
    if row["summary_model_id"] == model_id:
        bindings.append(SUMMARY_MODEL)
    config_bindings = (
        ("question_generation_config", "model_id", QUESTION_MODEL),
        ("image_processing_config", "model_id", IMAGE_PROCESSING_MODEL),
        ("vlm_config", "model_id", VLM_MODEL),
        ("asr_config", "model_id", ASR_MODEL),
        ("wiki_config", "synthesis_model_id", WIKI_SYNTHESIS_MODEL),
        ("auto_tag_config", "model_id", AUTO_TAG_MODEL),
    )
    for column, path, binding in config_bindings:
        if _json_object(row[column]).get(path) == model_id:
            bindings.append(binding)
    return bindings


def _agent_bindings(config: Mapping[str, object], model_id: str) -> list[str]:
    bindings = []
    for key, binding in (
        ("model_id", CHAT_MODEL),
        ("rerank_model_id", RERANK_MODEL),
        ("vlm_model_id", VLM_MODEL),
        ("asr_model_id", ASR_MODEL),
        ("query_understand_model_id", QUERY_UNDERSTAND_MODEL),
    ):
        if config.get(key) == model_id:
            bindings.append(binding)
    suggestions = config.get("question_suggestions")
    follow_ups = (
        suggestions.get("follow_ups") if isinstance(suggestions, Mapping) else None
    )
    if isinstance(follow_ups, Mapping) and follow_ups.get("model_id") == model_id:
        bindings.append(FOLLOW_UP_MODEL)
    return bindings


__all__ = ["ModelUsageRepositoryError", "SQLModelUsageRepository", "metadata"]
