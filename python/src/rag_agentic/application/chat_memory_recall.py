"""Inject the memory service's ready-to-use prompt into one chat turn."""

from __future__ import annotations

import logging
from typing import Any, Callable, Protocol

from rag_agentic.application.chat_manage import ChatManage
from rag_agentic.application.chat_pipeline import EventType, MEMORY_RECALL, NextPlugin, PluginError

logger = logging.getLogger(__name__)


class MemoryRecall(Protocol):
    prompt: str
    items: list[Any]


class MemoryRecallService(Protocol):
    def recall(self, query: str) -> MemoryRecall: ...


class ChatMemoryRecallPlugin:
    """Read turn memories without an LLM call and expose them to chat prompt."""

    def __init__(
        self,
        event_manager: Any | None,
        memory_service: MemoryRecallService | None,
        *,
        emit_recalled: Callable[[str, list[dict[str, str]]], None] | None = None,
    ) -> None:
        self._memory_service = memory_service
        self._emit_recalled = emit_recalled
        if event_manager is not None:
            event_manager.register(self)

    def activation_events(self) -> list[EventType]:
        return [MEMORY_RECALL]

    def on_event(
        self,
        context: Any,
        event_type: EventType,
        chat_manage: ChatManage,
        next_plugin: NextPlugin,
    ) -> PluginError | None:
        if self._memory_service is None:
            return next_plugin()
        try:
            recall = self._memory_service.recall(chat_manage.query)
        except Exception:
            logger.warning("chat memory recall failed session_id=%s", chat_manage.session_id, exc_info=True)
            return next_plugin()
        if not recall.prompt:
            return next_plugin()

        chat_manage.memory_prompt = recall.prompt
        chat_manage.used_memories = [
            _used_memory(item) for item in recall.items
            if item is not None and _item_id(item)
        ]
        if self._emit_recalled is not None and chat_manage.used_memories:
            try:
                self._emit_recalled(
                    chat_manage.session_id, chat_manage.used_memories
                )
            except Exception:
                logger.warning("memory recalled event emission failed", exc_info=True)
        return next_plugin()


def _item_id(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get("id") or "")
    return str(getattr(item, "id", "") or "")


def _used_memory(item: Any) -> dict[str, str]:
    if isinstance(item, dict):
        return {
            "id": str(item.get("id") or ""),
            "kind": str(item.get("kind") or ""),
            "content": str(item.get("content") or ""),
        }
    return {
        "id": _item_id(item),
        "kind": str(getattr(item, "kind", "") or ""),
        "content": str(getattr(item, "content", "") or ""),
    }


__all__ = ["ChatMemoryRecallPlugin", "MemoryRecall", "MemoryRecallService"]
