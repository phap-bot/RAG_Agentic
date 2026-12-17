"""Stable model-reference details returned when deletion is blocked."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


EMBEDDING_MODEL = "embedding_model"
SUMMARY_MODEL = "summary_model"
QUESTION_MODEL = "question_model"
IMAGE_PROCESSING_MODEL = "image_processing_model"
VLM_MODEL = "vlm_model"
ASR_MODEL = "asr_model"
WIKI_SYNTHESIS_MODEL = "wiki_synthesis_model"
AUTO_TAG_MODEL = "auto_tag_model"
CHAT_MODEL = "chat_model"
RERANK_MODEL = "rerank_model"
QUERY_UNDERSTAND_MODEL = "query_understand_model"
FOLLOW_UP_MODEL = "follow_up_model"
EXTRACT_MODEL = "extract_model"

MODEL_USAGE_LIST_LIMIT = 50


@dataclass(frozen=True, slots=True)
class ModelUsageResource:
    id: str
    name: str
    bindings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelUsageMemory:
    bindings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelUsageDetails:
    knowledge_bases: tuple[ModelUsageResource, ...] = ()
    agents: tuple[ModelUsageResource, ...] = ()
    long_term_memory: ModelUsageMemory = ModelUsageMemory()
    knowledge_base_total: int = 0
    agent_total: int = 0

    def in_use(self) -> bool:
        return (
            self.knowledge_base_total > 0
            or self.agent_total > 0
            or bool(self.knowledge_bases)
            or bool(self.agents)
            or bool(self.long_term_memory.bindings)
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the Go-compatible JSON field names and array values."""
        return {
            "knowledge_bases": [
                {"id": item.id, "name": item.name, "bindings": list(item.bindings)}
                for item in self.knowledge_bases
            ],
            "agents": [
                {"id": item.id, "name": item.name, "bindings": list(item.bindings)}
                for item in self.agents
            ],
            "long_term_memory": {
                "bindings": list(self.long_term_memory.bindings)
            },
            "knowledge_base_total": self.knowledge_base_total,
            "agent_total": self.agent_total,
        }
