"""Manual memory item writes shared by the user memory API."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
from typing import Callable

from rag_agentic.application.memory_extraction_ranking import MemoryExtractionEmbeddingStore
from rag_agentic.application.memory_extraction_worker import MemoryExtractionConfig
from rag_agentic.application.repository.memory import (
    MemoryConflictError,
    MemoryItemNotFoundError,
    MemoryRepository,
)
from rag_agentic.models.memory import (
    MEMORY_KINDS,
    MEMORY_ORIGIN_MANUAL,
    MEMORY_STATUS_ACTIVE,
    MEMORY_STATUS_PENDING,
    MEMORY_STATUS_ARCHIVED,
    MEMORY_STATUS_SUPERSEDED,
    MemoryItem,
    MemorySettings,
    MemoryScope,
    MemoryTopicView,
    MEMORY_WRITE_EXPLICIT_ONLY,
    is_mostly_redacted_memory,
    memory_fingerprint,
    memory_item_key,
    normalize_memory_for_match,
    redact_sensitive_memory,
    sanitize_memory_content,
    sanitize_memory_topic,
)

_logger = logging.getLogger(__name__)
_MANUAL_IMPORTANCE_DEFAULT = 3
_DUPLICATE_SCAN_LIMIT = 200


class MemoryItemWriteError(ValueError):
    """A user supplied memory cannot be written as requested."""


class MemoryItemDisabledError(MemoryItemWriteError):
    """Workspace or user memory is disabled for a create operation."""


class MemoryItemSensitiveContentError(MemoryItemWriteError):
    """Sensitive input was mostly redacted and cannot be retained."""


class MemoryTopicNotFoundError(LookupError):
    """A topic is missing or has already been promoted."""


class MemoryItemManager:
    """Apply memory domain rules before and after scoped repository writes."""

    def __init__(
        self,
        repository: MemoryRepository,
        config_for_tenant: Callable[[int], MemoryExtractionConfig | None],
        *,
        after_change: Callable[[MemoryScope], None],
        embedding_store: MemoryExtractionEmbeddingStore,
    ) -> None:
        self._repository = repository
        self._config_for_tenant = config_for_tenant
        self._after_change = after_change
        self._embedding_store = embedding_store

    def create_item(
        self, scope: MemoryScope, kind: str, content: str, importance: int
    ) -> MemoryItem:
        config = self._enabled_config(scope)
        scope = self._current_scope(scope)
        if kind not in MEMORY_KINDS:
            kind = "fact"
        if importance <= 0:
            importance = _MANUAL_IMPORTANCE_DEFAULT
        return self._write_manual_item(
            scope,
            config,
            MemoryItem(
                id="",
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                kind=kind,
                content=content,
                importance=_clamp_importance(importance),
                origin=MEMORY_ORIGIN_MANUAL,
                status=MEMORY_STATUS_ACTIVE,
                valid_from=datetime.now(timezone.utc),
            ),
        )

    def promote_topic(self, scope: MemoryScope, topic_id: str) -> MemoryItem:
        config = self._enabled_config(scope)
        scope = self._current_scope(scope)
        stat = self._repository.topic_by_id(scope, topic_id)
        if stat is None or stat.promoted_at is not None:
            raise MemoryTopicNotFoundError("memory topic not found")
        item = self._write_manual_item(
            scope,
            config,
            MemoryItem(
                id="",
                tenant_id=scope.tenant_id,
                subject_id=scope.subject_id,
                kind="interest",
                content=stat.topic,
                topic=stat.topic,
                importance=3,
                origin=MEMORY_ORIGIN_MANUAL,
                status=MEMORY_STATUS_ACTIVE,
                valid_from=datetime.now(timezone.utc),
            ),
        )
        try:
            self._repository.mark_topic_promoted(scope, stat.normalized_key)
        except Exception:
            _logger.warning("memory topic promotion marker failed", exc_info=True)
        return item

    def list_topics(
        self, scope: MemoryScope, *, limit: int, offset: int
    ) -> tuple[list[MemoryTopicView], int]:
        stats, total = self._repository.list_unpromoted_topics(
            scope, limit=limit, offset=offset
        )
        config = self._config_for_tenant(scope.tenant_id)
        threshold = config.effective_interest_threshold if config is not None else 3
        views = [
            MemoryTopicView(
                id=stat.id,
                topic=stat.topic,
                aliases=stat.aliases,
                hits=stat.hits,
                threshold=threshold,
                last_seen_at=stat.last_seen_at,
            )
            for stat in stats
        ]
        return views, total

    def delete_topic(self, scope: MemoryScope, topic_id: str) -> None:
        scope = self._current_scope(scope)
        stat = self._repository.topic_by_id(scope, topic_id)
        if stat is None or stat.promoted_at is not None:
            raise MemoryTopicNotFoundError("memory topic not found")
        seen: set[str] = set()
        labels = ((stat.topic,) if stat.topic else ()) + stat.aliases
        for label in labels:
            fingerprint = memory_fingerprint(sanitize_memory_content(label))
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            try:
                self._repository.add_tombstone(
                    scope, topic=stat.topic, fingerprint=fingerprint
                )
            except Exception:
                _logger.warning("memory topic rejection tombstone failed", exc_info=True)
        self._repository.delete_topic(scope, topic_id)

    def _write_manual_item(
        self, scope: MemoryScope, config: MemoryExtractionConfig, item: MemoryItem
    ) -> MemoryItem:
        content = self._safe_content(item.content)
        if self._repository.has_tombstone(scope, memory_fingerprint(content)):
            raise MemoryItemWriteError("memory was previously forgotten")
        item.content = content
        item.topic = sanitize_memory_topic(item.topic)
        item.normalized_key = memory_item_key(item.topic, content)
        existing = self._repository.find_active_by_key(scope, item.normalized_key)
        if (
            existing is not None
            and existing.status == MEMORY_STATUS_ACTIVE
            and sanitize_memory_content(existing.content) == content
        ):
            return existing

        replacement = existing
        if replacement is None:
            duplicate, incoming_is_longer = self._find_contained_duplicate(
                scope, item.kind, content
            )
            if (
                duplicate is not None
                and not incoming_is_longer
                and duplicate.status == MEMORY_STATUS_ACTIVE
            ):
                return duplicate
            replacement = duplicate

        saved = self._repository.save_item(
            scope,
            item,
            replaces_id=replacement.id if replacement is not None else "",
            pending_limit=config.effective_max_items,
        )
        self._enforce_capacity(scope, config)
        self._after_item_change(scope, config, saved)
        return saved

    def update_item(
        self, scope: MemoryScope, item_id: str, content: str, importance: int
    ) -> MemoryItem:
        scope = self._current_scope(scope)
        existing = self._repository.get_item(scope, item_id)
        if existing is None:
            raise LookupError("memory item not found")
        content = self._safe_content(content)
        normalized_key = memory_item_key(sanitize_memory_topic(existing.topic), content)
        importance = _clamp_importance(importance)
        self._repository.update_item_content(
            scope,
            item_id,
            content=content,
            normalized_key=normalized_key,
            importance=importance,
            origin=MEMORY_ORIGIN_MANUAL,
        )
        updated = self._repository.get_item(scope, item_id)
        if updated is None:
            raise LookupError("memory item not found")
        config = self._config_for_tenant(scope.tenant_id)
        if config is not None:
            self._after_item_change(scope, config, updated)
        else:
            self._rebuild_block_best_effort(scope)
        return updated

    def delete_item(self, scope: MemoryScope, item_id: str) -> None:
        scope = self._current_scope(scope)
        existing = self._repository.get_item(scope, item_id)
        if existing is None:
            raise MemoryItemNotFoundError("memory item not found")
        try:
            self._repository.add_tombstone(
                scope,
                topic=existing.topic,
                fingerprint=memory_fingerprint(existing.content),
                source_message_id=existing.source_message_id or "",
            )
        except Exception:
            _logger.warning("memory delete tombstone failed", exc_info=True)
        self._repository.delete_item(scope, item_id)
        self._rebuild_block_best_effort(scope)

    def confirm_item(self, scope: MemoryScope, item_id: str) -> MemoryItem:
        scope = self._current_scope(scope)
        existing = self._repository.get_item(scope, item_id)
        if existing is None:
            raise MemoryItemNotFoundError("memory item not found")
        self._repository.confirm_pending_item(scope, item_id)
        config = self._config_for_tenant(scope.tenant_id)
        if config is not None:
            self._enforce_capacity(scope, config)
        self._rebuild_block_best_effort(scope)
        confirmed = self._repository.get_item(scope, item_id)
        if confirmed is None:
            raise MemoryItemNotFoundError("memory item not found")
        return confirmed

    def reject_item(self, scope: MemoryScope, item_id: str) -> None:
        scope = self._current_scope(scope)
        existing = self._repository.get_item(scope, item_id)
        if existing is None:
            raise MemoryItemNotFoundError("memory item not found")
        if existing.status != MEMORY_STATUS_PENDING:
            raise MemoryConflictError("only pending items can be rejected")
        self._repository.reject_pending_item(scope, item_id)
        self._rebuild_block_best_effort(scope)

    def get_settings(self, scope: MemoryScope) -> MemorySettings:
        config = self._config_for_tenant(scope.tenant_id)
        subject = self._repository.get_subject(scope)
        workspace_enabled = config.enabled if config is not None else False
        user_enabled = subject.enabled if subject is not None else True
        item_count = subject.item_count if subject is not None else 0
        try:
            item_count = self._repository.count_active(scope)
        except Exception:
            _logger.warning("memory settings count failed", exc_info=True)
        write_mode = config.write_mode if config is not None else ""
        return MemorySettings(
            workspace_enabled=workspace_enabled,
            user_enabled=user_enabled,
            effective=workspace_enabled and user_enabled,
            write_mode=write_mode or MEMORY_WRITE_EXPLICIT_ONLY,
            item_count=item_count,
            max_items=config.effective_max_items if config is not None else 200,
        )

    def set_enabled(self, scope: MemoryScope, enabled: bool) -> None:
        self._repository.update_subject_enabled(scope, enabled)

    def clear(self, scope: MemoryScope) -> int:
        scope = self._current_scope(scope)
        self._tombstone_everything(scope)
        removed = self._repository.delete_all_items(scope)
        self._repository.delete_all_topics(scope)
        self._repository.delete_all_document_affinity(scope)
        self._rebuild_block_best_effort(scope)
        return removed

    def _enabled_config(self, scope: MemoryScope) -> MemoryExtractionConfig:
        config = self._config_for_tenant(scope.tenant_id)
        if config is None or not config.enabled:
            raise MemoryItemDisabledError("memory is disabled")
        subject = self._repository.ensure_subject(scope)
        if not subject.enabled:
            raise MemoryItemDisabledError("memory is disabled")
        return config

    def _current_scope(self, scope: MemoryScope) -> MemoryScope:
        subject = self._repository.ensure_subject(scope)
        return scope.with_generation(subject.extraction_state.generation)

    @staticmethod
    def _safe_content(content: str) -> str:
        sanitized = sanitize_memory_content(content)
        if not sanitized:
            raise MemoryItemWriteError("memory: empty content")
        redacted, changed = redact_sensitive_memory(sanitized)
        if changed and is_mostly_redacted_memory(redacted):
            raise MemoryItemSensitiveContentError("memory contains mostly sensitive material")
        return sanitize_memory_content(redacted) if changed else sanitized

    def _find_contained_duplicate(
        self, scope: MemoryScope, kind: str, content: str
    ) -> tuple[MemoryItem | None, bool]:
        normalized = normalize_memory_for_match(content)
        if not normalized:
            return None, False
        for candidate in self._repository.list_live(scope, kind, _DUPLICATE_SCAN_LIMIT):
            existing = normalize_memory_for_match(candidate.content)
            if not existing:
                continue
            if normalized in existing:
                return candidate, False
            if existing in normalized:
                return candidate, True
        return None, False

    def _enforce_capacity(self, scope: MemoryScope, config: MemoryExtractionConfig) -> None:
        try:
            if self._repository.count_active(scope) > config.effective_max_items:
                self._repository.archive_lowest_ranked(scope, config.effective_max_items)
        except Exception:
            _logger.warning("memory capacity enforcement failed", exc_info=True)

    def _after_item_change(
        self, scope: MemoryScope, config: MemoryExtractionConfig, item: MemoryItem
    ) -> None:
        self._rebuild_block_best_effort(scope)
        self._embedding_store.store(scope, config, item)

    def _rebuild_block_best_effort(self, scope: MemoryScope) -> None:
        try:
            self._after_change(scope)
        except Exception:
            _logger.warning("memory block rebuild failed", exc_info=True)

    def _tombstone_everything(self, scope: MemoryScope) -> None:
        budget = 500
        for status in (
            MEMORY_STATUS_ACTIVE,
            MEMORY_STATUS_PENDING,
            MEMORY_STATUS_ARCHIVED,
            MEMORY_STATUS_SUPERSEDED,
        ):
            if budget <= 0:
                return
            try:
                items, _ = self._repository.list_items(scope, status=status, limit=budget)
            except Exception:
                _logger.warning(
                    "memory clear could not list status=%s for tombstones", status, exc_info=True
                )
                continue
            for item in items:
                try:
                    self._repository.add_tombstone(
                        scope,
                        topic=item.topic,
                        fingerprint=memory_fingerprint(item.content),
                        source_message_id=item.source_message_id or "",
                    )
                except Exception:
                    _logger.warning("memory clear tombstone failed", exc_info=True)
                budget -= 1


def _clamp_importance(importance: int) -> int:
    return min(max(importance, 1), 5)


__all__ = [
    "MemoryItemDisabledError",
    "MemoryItemManager",
    "MemoryItemSensitiveContentError",
    "MemoryItemWriteError",
    "MemoryTopicNotFoundError",
]
