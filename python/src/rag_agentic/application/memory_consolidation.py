"""Offline memory review: merge repeated notes and demote stale tasks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
from typing import Callable, Protocol, Sequence

from rag_agentic.application.memory_embeddings import cosine_similarity
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.memory_lexical import tokenize_memory_text
from rag_agentic.application.repository.memory import MemoryRepository
from rag_agentic.models.api import Message, Options
from rag_agentic.models.memory import (
    MEMORY_ORIGIN_EXTRACTED,
    MEMORY_STATUS_ACTIVE,
    MemoryItem,
    MemoryScope,
    memory_item_key,
    sanitize_memory_content,
)

_logger = logging.getLogger(__name__)
CONSOLIDATION_INTERVAL = timedelta(hours=24)
FORCED_CONSOLIDATION_INTERVAL = timedelta(minutes=1)
CONSOLIDATE_MIN_ITEMS = 6
CONSOLIDATE_MAX_CLUSTERS = 3
FORCED_MAX_CLUSTERS = 8
CONSOLIDATE_MIN_OVERLAP = 0.55
FORCED_MIN_OVERLAP = 0.3
CONSOLIDATE_MIN_COSINE = 0.86
FORCED_MIN_COSINE = 0.75
STALE_TASK_AGE = timedelta(days=45)

CONSOLIDATION_SYSTEM_PROMPT = """你在整理一个人的长期记忆。下面几条记录说的是同一件事，请合并成一条。

规则：
- 只用这些记录里已有的信息，不要补充、不要推测。
- 如果它们互相矛盾，以日期最新的一条为准。
- 保留最具体的细节（具体的名称、数字、版本），丢掉重复的说法。
- 用记录本身的语言，一句话，不超过 60 字。
- 只输出 JSON：{\"statement\":\"合并后的一句话\"}
- 如果这些记录其实不是同一件事，输出 {\"statement\":\"\"}。"""

CONSOLIDATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "memory_consolidation",
        "schema": {
            "type": "object",
            "properties": {"statement": {"type": "string"}},
            "required": ["statement"],
        },
    },
}


@dataclass(frozen=True, slots=True)
class MemoryConsolidationResult:
    merged: int = 0
    demoted: int = 0
    expired: int = 0
    reviewed: int = 0
    candidates: int = 0
    skipped: str = ""


class ConsolidationChatModel(Protocol):
    def chat(self, messages: Sequence[Message], options: Options): ...


class MemoryConsolidator:
    def __init__(
        self,
        repository: MemoryRepository,
        model_for_id: Callable[[int, str], ConsolidationChatModel],
        *,
        after_change: Callable[[MemoryScope], None],
        store_embedding: Callable[[MemoryScope, MemoryExtractionConfig, MemoryItem], bool],
        backfill_embeddings: Callable[[MemoryScope, MemoryExtractionConfig, int], int],
    ):
        self._repository = repository
        self._model_for_id = model_for_id
        self._after_change = after_change
        self._store_embedding = store_embedding
        self._backfill_embeddings = backfill_embeddings

    def review(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        model_id: str,
        *,
        force: bool = False,
    ) -> MemoryConsolidationResult:
        subject = self._repository.get_subject(scope)
        if subject is None:
            return MemoryConsolidationResult()
        now = datetime.now(timezone.utc)
        last_review = subject.forced_consolidated_at if force else subject.consolidated_at
        interval = FORCED_CONSOLIDATION_INTERVAL if force else CONSOLIDATION_INTERVAL
        if last_review is not None and now - _utc(last_review) < interval:
            return MemoryConsolidationResult(skipped="too_soon" if force else "")

        if force:
            self._repository.mark_consolidated(scope, forced=True)
        try:
            expired = self._repository.expire_overdue(scope)
        except Exception:
            _logger.warning("expired memory cleanup failed", exc_info=True)
            expired = 0
        items, _ = self._repository.list_items(
            scope,
            status=MEMORY_STATUS_ACTIVE,
            limit=config.effective_max_items,
        )
        demoted = self._demote_stale_tasks(scope, items, now)
        result = MemoryConsolidationResult(reviewed=len(items), demoted=demoted, expired=expired)

        if not force and len(items) < CONSOLIDATE_MIN_ITEMS:
            result = MemoryConsolidationResult(
                demoted=demoted,
                expired=expired,
                reviewed=len(items),
                skipped="too_few_items",
            )
        else:
            merged, candidates, skipped = self._merge_redundant(
                scope, config, model_id, items, force=force
            )
            result = MemoryConsolidationResult(
                merged=merged,
                demoted=demoted,
                expired=expired,
                reviewed=len(items),
                candidates=candidates,
                skipped=skipped,
            )

        self._backfill_embeddings(scope, config, 200)
        self._repository.mark_consolidated(scope)
        if result.merged or result.demoted or result.expired:
            self._after_change(scope)
        return result

    def _demote_stale_tasks(
        self, scope: MemoryScope, items: Sequence[MemoryItem], now: datetime
    ) -> int:
        cutoff = now - STALE_TASK_AGE
        demoted = 0
        for item in items:
            if item.kind != "task" or item.importance <= 1:
                continue
            last = _utc(item.valid_from) if item.valid_from is not None else datetime.min.replace(tzinfo=timezone.utc)
            if item.last_used_at is not None:
                last = max(last, _utc(item.last_used_at))
            if last > cutoff:
                continue
            try:
                self._repository.update_item_content(
                    scope,
                    item.id,
                    content=item.content,
                    normalized_key=item.normalized_key,
                    importance=1,
                    origin=item.origin,
                )
            except Exception:
                _logger.warning("stale memory task demotion failed item_id=%s", item.id, exc_info=True)
                continue
            demoted += 1
        return demoted

    def _merge_redundant(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        model_id: str,
        items: Sequence[MemoryItem],
        *,
        force: bool,
    ) -> tuple[int, int, str]:
        overlap = FORCED_MIN_OVERLAP if force else CONSOLIDATE_MIN_OVERLAP
        cosine = FORCED_MIN_COSINE if force else CONSOLIDATE_MIN_COSINE
        maximum = FORCED_MAX_CLUSTERS if force else CONSOLIDATE_MAX_CLUSTERS
        clusters = self._merge_candidates(scope, config, items, overlap, cosine)
        candidate_count = len(clusters)
        if not clusters:
            return 0, 0, "no_candidates"

        declined = 0
        merged = 0
        for cluster in clusters[:maximum]:
            statement, unavailable = self._call_model(scope.tenant_id, model_id, cluster)
            if unavailable:
                return merged, candidate_count, "model_unavailable"
            statement = sanitize_memory_content(statement)
            if not statement:
                declined += 1
                continue
            primary = cluster[0]
            replacement = MemoryItem(
                id="",
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                kind=primary.kind,
                topic=primary.topic,
                content=statement,
                normalized_key=memory_item_key(primary.topic, statement),
                importance=primary.importance,
                origin=primary.origin or MEMORY_ORIGIN_EXTRACTED,
                source_session_id=primary.source_session_id,
                source_message_id=primary.source_message_id,
            )
            try:
                saved = self._repository.save_item(
                    scope,
                    replacement,
                    replaces_id=primary.id,
                    pending_limit=config.effective_max_items,
                )
            except Exception:
                _logger.warning("memory consolidation write failed", exc_info=True)
                continue
            self._store_embedding(scope, config, saved)
            for item in cluster:
                if item.id == saved.id:
                    continue
                try:
                    self._repository.supersede_item(scope, item.id, saved.id)
                except Exception:
                    _logger.warning(
                        "memory consolidation supersede failed item_id=%s", item.id, exc_info=True
                    )
            merged += 1
        if merged == 0 and declined:
            return 0, candidate_count, "model_declined"
        return merged, candidate_count, ""

    def _merge_candidates(
        self,
        scope: MemoryScope,
        config: MemoryExtractionConfig,
        items: Sequence[MemoryItem],
        min_overlap: float,
        min_cosine: float,
    ) -> list[list[MemoryItem]]:
        tokens = {item.id: set(tokenize_memory_text(f"{item.topic} {item.content}")) for item in items}
        vectors: dict[str, tuple[float, ...]] = {}
        if config.enabled and config.vector_recall is not False and config.embedding_model_id:
            vectors = self._repository.item_embeddings(
                scope, [item.id for item in items], config.embedding_model_id
            )

        clusters: list[list[MemoryItem]] = []
        taken: set[str] = set()
        for index, item in enumerate(items):
            if item.id in taken:
                continue
            group = [item]
            for other in items[index + 1 :]:
                if other.id in taken or other.kind != item.kind:
                    continue
                left, right = tokens[item.id], tokens[other.id]
                union = len(left | right)
                overlap = len(left & right) / union if union else 0.0
                left_vector, right_vector = vectors.get(item.id), vectors.get(other.id)
                similar_vector = (
                    left_vector is not None
                    and right_vector is not None
                    and len(left_vector) == len(right_vector)
                    and cosine_similarity(left_vector, right_vector) >= min_cosine
                )
                if overlap < min_overlap and not similar_vector:
                    continue
                group.append(other)
                taken.add(other.id)
            if len(group) > 1:
                taken.add(item.id)
                clusters.append(group)
        return clusters

    def _call_model(
        self, tenant_id: int, model_id: str, cluster: Sequence[MemoryItem]
    ) -> tuple[str, bool]:
        if not model_id:
            return "", True
        try:
            model = self._model_for_id(tenant_id, model_id)
            prompt = "".join(
                f"- ({_utc(item.valid_from).date().isoformat() if item.valid_from else ''}) "
                f"{sanitize_memory_content(item.content)}\n"
                for item in cluster
            )
            response = model.chat(
                [
                    Message(role="system", content=CONSOLIDATION_SYSTEM_PROMPT),
                    Message(role="user", content=prompt),
                ],
                Options(
                    temperature=0.0,
                    max_completion_tokens=600,
                    thinking=False,
                    format=CONSOLIDATION_SCHEMA,
                ),
            )
        except Exception:
            _logger.warning("memory consolidation model unavailable", exc_info=True)
            return "", True
        if response is None:
            return "", True
        try:
            content = response.content.strip()
            start, end = content.find("{"), content.rfind("}")
            if start < 0 or end <= start:
                return "", False
            parsed = json.loads(content[start : end + 1])
            statement = parsed.get("statement") if isinstance(parsed, dict) else None
            return (statement.strip(), False) if isinstance(statement, str) else ("", False)
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            return "", False


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


__all__ = ["MemoryConsolidationResult", "MemoryConsolidator"]
