"""Persist the user and incomplete assistant rows for one chat turn."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging

from rag_agentic.application.repository.message import (
    ConversationMessage,
    MessageRepository,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PersistedTurnMessages:
    """Message identifiers returned to the stream/session boundary."""

    user_message_id: str
    assistant_message: ConversationMessage
    created_user_message: bool
    created_assistant_message: bool


class SessionTurnMessageService:
    """Create a turn's history rows with rollback for partial creation.

    Existing user/assistant IDs represent rows created by an upstream handoff
    and are reused. A newly-created user row is soft-deleted if creating its
    assistant placeholder fails, matching the Go session handler.
    """

    def __init__(self, messages: MessageRepository) -> None:
        self._messages = messages

    def persist_turn_messages(
        self,
        session_id: str,
        user_content: str,
        request_id: str,
        *,
        user_message_id: str = "",
        user_message: ConversationMessage | None = None,
        assistant_message: ConversationMessage | None = None,
        now: datetime | None = None,
    ) -> PersistedTurnMessages:
        if not session_id:
            raise ValueError("session ID is required")
        created_user = False
        created_assistant = False
        created_user_id = user_message_id
        turn_created_at = now or datetime.now(timezone.utc)

        if not created_user_id:
            user = user_message or ConversationMessage(
                id="",
                session_id=session_id,
                role="user",
                content=user_content,
                request_id=request_id,
                is_completed=True,
            )
            if user.session_id != session_id or user.role != "user":
                raise ValueError("user message must belong to the turn session")
            user = replace(
                user,
                id="",
                content=user_content,
                request_id=request_id,
                is_completed=True,
                created_at=turn_created_at,
            )
            user = self._messages.create_message(user)
            created_user_id = user.id
            created_user = True

        assistant = assistant_message or ConversationMessage(
            id="",
            session_id=session_id,
            role="assistant",
            content="",
            request_id=request_id,
            is_completed=False,
            created_at=turn_created_at,
        )
        if assistant.session_id != session_id or assistant.role != "assistant":
            if created_user:
                self._rollback_user(session_id, created_user_id)
            raise ValueError("assistant placeholder must belong to the turn session")

        if not assistant.id:
            try:
                assistant = replace(
                    assistant,
                    created_at=turn_created_at,
                )
                assistant = self._messages.create_message(assistant)
                created_assistant = True
            except Exception:
                if created_user:
                    self._rollback_user(session_id, created_user_id)
                raise

        return PersistedTurnMessages(
            user_message_id=created_user_id,
            assistant_message=assistant,
            created_user_message=created_user,
            created_assistant_message=created_assistant,
        )

    def _rollback_user(self, session_id: str, message_id: str) -> None:
        try:
            self._messages.delete_message(session_id, message_id)
        except Exception:
            logger.warning(
                "session turn rollback failed for user message %s",
                message_id,
                exc_info=True,
            )

    def rollback_persisted_turn(self, persisted: PersistedTurnMessages) -> None:
        """Remove rows created for a turn whose live-run claim failed."""
        if persisted.created_assistant_message:
            try:
                self._messages.delete_message(
                    persisted.assistant_message.session_id,
                    persisted.assistant_message.id,
                )
            except Exception:
                logger.warning(
                    "session turn rollback failed for assistant message %s",
                    persisted.assistant_message.id,
                    exc_info=True,
                )
        if persisted.created_user_message:
            self._rollback_user(
                persisted.assistant_message.session_id,
                persisted.user_message_id,
            )


__all__ = ["PersistedTurnMessages", "SessionTurnMessageService"]
