"""Python memory records and explicit tenant/subject scope values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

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
class MemorySubject:
    id: str
    tenant_id: int
    subject_id: str
    enabled: bool = True
    block_text: str = ""
    item_count: int = 0
    extract_cursor: datetime | None = None
    extraction_state: MemoryExtractionState = MemoryExtractionState()
    extract_scheduled_at: datetime | None = None


@dataclass(frozen=True, slots=True)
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


__all__ = [
    "MEMORY_KIND_FACT",
    "MEMORY_KIND_INTEREST",
    "MEMORY_KIND_PREFERENCE",
    "MEMORY_KIND_PROFILE",
    "MEMORY_KIND_TASK",
    "MEMORY_KINDS",
    "MEMORY_ORIGIN_EXPLICIT",
    "MEMORY_ORIGIN_EXTRACTED",
    "MEMORY_ORIGIN_MANUAL",
    "MEMORY_STATUS_ACTIVE",
    "MEMORY_STATUS_ARCHIVED",
    "MEMORY_STATUS_PENDING",
    "MEMORY_STATUS_SUPERSEDED",
    "RESIDENT_MEMORY_KINDS",
    "MemoryItem",
    "MemoryExtractionState",
    "MemoryScope",
    "MemorySubject",
]
