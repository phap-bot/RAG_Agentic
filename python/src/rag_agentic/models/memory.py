"""Python memory records and explicit tenant/subject scope values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import unicodedata

MEMORY_KIND_PROFILE = "profile"
MEMORY_KIND_PREFERENCE = "preference"
MEMORY_KIND_FACT = "fact"
MEMORY_KIND_TASK = "task"
MEMORY_KIND_INTEREST = "interest"

MEMORY_ORIGIN_EXPLICIT = "explicit"
MEMORY_ORIGIN_EXTRACTED = "extracted"
MEMORY_ORIGIN_MANUAL = "manual"

MEMORY_STATUS_ACTIVE = "active"
MEMORY_STATUS_SUPERSEDED = "superseded"
MEMORY_STATUS_ARCHIVED = "archived"
MEMORY_STATUS_PENDING = "pending"
MEMORY_DEFAULT_MAX_ITEMS = 200
MEMORY_REJECTED_MESSAGE_WINDOW_SECONDS = 3600
MEMORY_MAX_TOMBSTONES = 500

MEMORY_KINDS = (
    MEMORY_KIND_PROFILE,
    MEMORY_KIND_PREFERENCE,
    MEMORY_KIND_FACT,
    MEMORY_KIND_TASK,
    MEMORY_KIND_INTEREST,
)
RESIDENT_MEMORY_KINDS = (
    MEMORY_KIND_PROFILE,
    MEMORY_KIND_PREFERENCE,
    MEMORY_KIND_INTEREST,
)


@dataclass(frozen=True, slots=True)
class MemoryScope:
    """A memory space selected by tenant and principal, never by item ID alone."""

    tenant_id: int
    subject_id: str
    generation: str | None = None

    @property
    def valid(self) -> bool:
        return self.tenant_id > 0 and bool(self.subject_id)

    def with_generation(self, generation: str) -> MemoryScope:
        if self.generation is not None:
            return self
        return MemoryScope(self.tenant_id, self.subject_id, generation)


@dataclass(frozen=True, slots=True)
class MemoryExtractionState:
    generation: str = ""
    lease_id: str = ""
    lease_until: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryMessageCursor:
    """Stable message boundary; the ID breaks ties at equal timestamps."""

    at: datetime | None = None
    id: str = ""

    def after(self, other: MemoryMessageCursor) -> bool:
        left_at, right_at = _utc_cursor_time(self.at), _utc_cursor_time(other.at)
        return left_at > right_at or (left_at == right_at and self.id > other.id)


@dataclass(frozen=True, slots=True)
class MemoryExtractionSession:
    tenant_id: int
    subject_id: str
    session_id: str
    revision: int = 0
    cursor: MemoryMessageCursor = MemoryMessageCursor()
    pending: bool = False
    failure_count: int = 0
    failure_code: str = ""
    failed_from: MemoryMessageCursor = MemoryMessageCursor()
    failed_to: MemoryMessageCursor = MemoryMessageCursor()
    failed_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryExtractionFailure:
    session: MemoryExtractionSession
    end: MemoryMessageCursor
    code: str


@dataclass(frozen=True, slots=True)
class MemoryExtractionBatch:
    retry_at: datetime | None = None
    sessions: tuple[MemoryExtractionSession, ...] = ()


@dataclass(frozen=True, slots=True)
class MemoryTranscriptMessage:
    """Message fields consumed by the background extraction worker."""

    id: str
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True, slots=True)
class MemorySubject:
    id: str
    tenant_id: int
    subject_id: str
    enabled: bool = True
    block_text: str = ""
    block_updated_at: datetime | None = None
    item_count: int = 0
    last_extracted_at: datetime | None = None
    extract_cursor: datetime | None = None
    extraction_state: MemoryExtractionState = MemoryExtractionState()
    pending_sessions: tuple[str, ...] = ()
    extract_scheduled_at: datetime | None = None
    consolidated_at: datetime | None = None
    forced_consolidated_at: datetime | None = None


@dataclass(slots=True)
class MemoryItem:
    id: str
    tenant_id: int
    subject_id: str
    kind: str
    content: str
    topic: str = ""
    normalized_key: str = ""
    importance: int = 3
    origin: str = MEMORY_ORIGIN_EXTRACTED
    status: str = MEMORY_STATUS_ACTIVE
    source_session_id: str | None = None
    source_message_id: str | None = None
    valid_from: datetime | None = None
    invalid_at: datetime | None = None
    expires_at: datetime | None = None
    replaces_id: str = ""
    superseded_by: str | None = None
    last_used_at: datetime | None = None
    use_count: int = 0
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryTombstone:
    id: str
    tenant_id: int
    subject_id: str
    topic: str
    fingerprint: str
    source_message_id: str | None = None
    created_at: datetime | None = None


def _utc_cursor_time(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def normalize_memory_for_match(content: str) -> str:
    """Remove case, whitespace, and punctuation like Go's memory normalizer."""
    sanitized = "".join(
        " " if character in "\n\r\t" else "" if unicodedata.category(character) == "Cc" else character
        for character in content
    )
    sanitized = " ".join(sanitized.split())[:300].strip()
    sanitized = "".join(_simple_lower_character(character) for character in sanitized)
    return "".join(
        character
        for character in sanitized
        if unicodedata.category(character)[0] == "L" or unicodedata.category(character) == "Nd"
    )


def memory_fingerprint(content: str) -> str:
    """Return the stable SHA-256 suppression key for a forgotten statement."""
    normalized = normalize_memory_for_match(content)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""


def _simple_lower_character(character: str) -> str:
    if character == "\u0130":
        return "i"
    lowered = character.lower()
    return lowered if len(lowered) == 1 else character


__all__ = [
    "MEMORY_KIND_FACT",
    "MEMORY_KIND_INTEREST",
    "MEMORY_KIND_PREFERENCE",
    "MEMORY_KIND_PROFILE",
    "MEMORY_KIND_TASK",
    "MEMORY_KINDS",
    "MEMORY_DEFAULT_MAX_ITEMS",
    "MEMORY_MAX_TOMBSTONES",
    "MEMORY_ORIGIN_EXPLICIT",
    "MEMORY_ORIGIN_EXTRACTED",
    "MEMORY_ORIGIN_MANUAL",
    "MEMORY_STATUS_ACTIVE",
    "MEMORY_STATUS_ARCHIVED",
    "MEMORY_STATUS_PENDING",
    "MEMORY_STATUS_SUPERSEDED",
    "MEMORY_REJECTED_MESSAGE_WINDOW_SECONDS",
    "RESIDENT_MEMORY_KINDS",
    "MemoryItem",
    "MemoryExtractionState",
    "MemoryMessageCursor",
    "MemoryExtractionSession",
    "MemoryExtractionFailure",
    "MemoryExtractionBatch",
    "MemoryTranscriptMessage",
    "MemoryScope",
    "MemorySubject",
    "MemoryTombstone",
    "memory_fingerprint",
    "normalize_memory_for_match",
]
