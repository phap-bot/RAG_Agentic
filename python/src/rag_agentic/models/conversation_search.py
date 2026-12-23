"""Neutral records exchanged by conversation history search layers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class ConversationSearchMessage:
    id: str
    session_id: str
    session_title: str
    request_id: str
    role: str
    content: str
    created_at: datetime
    score: float = 0.0
    match_type: str = ""
    knowledge_id: str = ""


@dataclass(frozen=True, slots=True)
class ConversationSearchItem:
    session_id: str
    session_title: str
    created_at: datetime
    query_content: str
    answer_content: str
    request_id: str = ""
    score: float = 0.0
    match_type: str = ""


__all__ = ["ConversationSearchItem", "ConversationSearchMessage"]
