"""Workspace model defaults and model-selection rules.

Ports ``internal/types/default_settings.go``. Workspace choices are projected
onto each freshly loaded model list; they never alter persisted model rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any

KNOWLEDGE_QA = "KnowledgeQA"
EMBEDDING = "Embedding"
RERANK = "Rerank"
VLLM = "VLLM"
ASR = "ASR"
UTILITY = "Utility"


@dataclass(frozen=True)
class DefaultSettings:
    chat_model_id: str = ""
    utility_model_id: str = ""
    embedding_model_id: str = ""
    rerank_model_id: str = ""
    vlm_model_id: str = ""
    asr_model_id: str = ""

    @classmethod
    def from_value(cls, value: DefaultSettings | Mapping[str, Any] | None) -> DefaultSettings | None:
        if value is None or isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise ValueError("default settings must be an object")
        fields = (
            "chat_model_id",
            "utility_model_id",
            "embedding_model_id",
            "rerank_model_id",
            "vlm_model_id",
            "asr_model_id",
        )
        normalized = {}
        for field_name in fields:
            item = value.get(field_name, "")
            if item is None:
                item = ""
            if not isinstance(item, str):
                raise ValueError(f"default settings {field_name} must be a string")
            normalized[field_name] = item.strip()
        return cls(**normalized)

    def model_slots(self) -> tuple[tuple[str, str], ...]:
        return (
            (KNOWLEDGE_QA, self.chat_model_id),
            (EMBEDDING, self.embedding_model_id),
            (RERANK, self.rerank_model_id),
            (VLLM, self.vlm_model_id),
            (ASR, self.asr_model_id),
        )

    def apply_model_defaults(
        self, models: Sequence[MutableMapping[str, Any] | None]
    ) -> None:
        for model_type, selected_id in self.model_slots():
            if not selected_id or not _has_active_model(models, selected_id, model_type):
                continue
            for model in models:
                if model is None:
                    continue
                if model.get("id") == selected_id:
                    _append_default_for(model, model_type)
                if model.get("type") == model_type:
                    model["is_default"] = model.get("id") == selected_id

        if _has_active_model(models, self.utility_model_id, KNOWLEDGE_QA):
            for model in models:
                if model is not None and model.get("id") == self.utility_model_id:
                    _append_default_for(model, UTILITY)


def supports_type(model: Mapping[str, Any], model_type: str) -> bool:
    if model.get("type") == model_type:
        return True
    if model_type != VLLM or model.get("type") != KNOWLEDGE_QA:
        return False
    parameters = model.get("parameters") or {}
    return isinstance(parameters, Mapping) and parameters.get("supports_vision") is True


def pick_default_model(
    models: Sequence[Mapping[str, Any] | None], model_type: str
) -> Mapping[str, Any] | None:
    first = None
    deployment_default = None
    for model in models:
        if (
            model is None
            or not supports_type(model, model_type)
            or model.get("status") != "active"
        ):
            continue
        if model_type in _default_for(model):
            return model
        if deployment_default is None and model.get("type") == model_type and model.get("is_default") is True:
            deployment_default = model
        if first is None:
            first = model
    return deployment_default or first


def pick_utility_model(
    models: Sequence[Mapping[str, Any] | None],
) -> Mapping[str, Any] | None:
    for model in models:
        if (
            model is not None
            and model.get("type") == KNOWLEDGE_QA
            and model.get("status") == "active"
            and UTILITY in _default_for(model)
        ):
            return model
    return pick_default_model(models, KNOWLEDGE_QA)


def pick_chat_model(
    models: Sequence[Mapping[str, Any] | None], preferred_id: str = ""
) -> Mapping[str, Any] | None:
    if preferred_id and _has_active_model(models, preferred_id, KNOWLEDGE_QA):
        return next(model for model in models if model is not None and model.get("id") == preferred_id)
    return pick_default_model(models, KNOWLEDGE_QA)


def _has_active_model(
    models: Sequence[Mapping[str, Any] | None], model_id: str, model_type: str
) -> bool:
    if not model_id:
        return False
    return any(
        model is not None
        and model.get("id") == model_id
        and supports_type(model, model_type)
        and model.get("status") == "active"
        for model in models
    )


def _default_for(model: Mapping[str, Any]) -> Sequence[str]:
    value = model.get("default_for") or ()
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return value
    return ()


def _append_default_for(model: MutableMapping[str, Any], model_type: str) -> None:
    model["default_for"] = [*_default_for(model), model_type]


__all__ = [
    "ASR",
    "EMBEDDING",
    "KNOWLEDGE_QA",
    "RERANK",
    "UTILITY",
    "VLLM",
    "DefaultSettings",
    "pick_chat_model",
    "pick_default_model",
    "pick_utility_model",
    "supports_type",
]
