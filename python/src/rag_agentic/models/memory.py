"""Python memory records and explicit tenant/subject scope values."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import re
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
MEMORY_WRITE_EXPLICIT_ONLY = "explicit_only"
MEMORY_DEFAULT_MAX_ITEMS = 200
MEMORY_REJECTED_MESSAGE_WINDOW_SECONDS = 3600
MEMORY_MAX_TOMBSTONES = 500
MEMORY_REDACTED_PLACEHOLDER = "【已隐藏】"
_TOPIC_NOISE_RUNES = frozenset("的了地得之与和及在是有个等对于")
_TOPIC_NOISE_SUFFIXES = ("相关问题", "相关", "问题", "方面", "情况", "事宜", "工作", "方向")
_SENSITIVE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}", re.ASCII),
    re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}", re.ASCII),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}", re.ASCII),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}", re.ASCII),
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}", re.ASCII),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}", re.ASCII),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}", re.ASCII),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----", re.ASCII),
    re.compile(
        r"\b(password|passwd|pwd|secret|token|api[_\- ]?key|access[_\- ]?key)\b"
        r"\s*[:=＝：]\s*[^\s，。、；：！？,;]+",
        re.ASCII | re.IGNORECASE,
    ),
    re.compile(r"(密码|口令|密钥|秘钥)\s*[:=＝：是为]?\s*[^\s，。、；：！？,;]+"),
    re.compile(r"\b[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b", re.ASCII),
    re.compile(r"\b\d{4}[ \-]?\d{4}[ \-]?\d{4}[ \-]?\d{2,7}\b", re.ASCII),
    re.compile(r"\b1[3-9]\d{9}\b", re.ASCII),
    re.compile(r"\b[A-Za-z0-9_\-]{40,}\b", re.ASCII),
)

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


@dataclass(frozen=True, slots=True)
class MemorySettings:
    workspace_enabled: bool = False
    user_enabled: bool = True
    effective: bool = False
    write_mode: str = MEMORY_WRITE_EXPLICIT_ONLY
    item_count: int = 0
    max_items: int = MEMORY_DEFAULT_MAX_ITEMS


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


@dataclass(frozen=True, slots=True)
class MemoryTopicStat:
    id: str
    tenant_id: int
    subject_id: str
    normalized_key: str
    topic: str
    aliases: tuple[str, ...] = ()
    hits: int = 0
    last_seen_at: datetime | None = None
    promoted_at: datetime | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryTopicView:
    id: str
    topic: str
    aliases: tuple[str, ...] = ()
    hits: int = 0
    threshold: int = 3
    last_seen_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryDocAffinity:
    id: str
    tenant_id: int
    subject_id: str
    knowledge_id: str
    knowledge_base_id: str = ""
    title: str = ""
    hits: int = 0
    last_used_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class MemoryDocView:
    id: str
    knowledge_id: str
    knowledge_base_id: str
    title: str
    hits: int
    last_used_at: datetime | None


def _utc_cursor_time(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def normalize_memory_for_match(content: str) -> str:
    """Remove case, whitespace, and punctuation like Go's memory normalizer."""
    sanitized = sanitize_memory_content(content)
    sanitized = "".join(_simple_lower_character(character) for character in sanitized)
    return "".join(
        character
        for character in sanitized
        if unicodedata.category(character)[0] == "L" or unicodedata.category(character) == "Nd"
    )


def sanitize_memory_content(content: str) -> str:
    """Collapse controls and whitespace, then cap content at 300 code points."""
    sanitized = "".join(
        " " if character in "\n\r\t" else "" if unicodedata.category(character) == "Cc" else character
        for character in content
    )
    return " ".join(sanitized.split())[:300].strip()


def sanitize_memory_topic(topic: str) -> str:
    """Return a single-line topic label capped at 80 Unicode code points."""
    return sanitize_memory_content(topic)[:80].strip()


def normalize_topic_key(topic: str) -> str:
    """Preserve topic order while dropping noise characters and suffixes."""
    topic = "".join(_simple_lower_character(char) for char in topic.strip())
    key = "".join(
        character
        for character in topic
        if character not in _TOPIC_NOISE_RUNES
        and (unicodedata.category(character)[0] == "L" or unicodedata.category(character) == "Nd")
    )
    for suffix in _TOPIC_NOISE_SUFFIXES:
        trimmed = key.removesuffix(suffix)
        if trimmed and trimmed != key:
            key = trimmed
            break
    return key[:120]


def topic_similarity(left: str, right: str) -> float:
    """Dice score over normalized character bigrams, matching Go's topic tier."""
    left_grams, right_grams = _topic_bigrams(left), _topic_bigrams(right)
    if not left_grams or not right_grams:
        return 0.0
    shared = len(left_grams & right_grams)
    return 2 * shared / (len(left_grams) + len(right_grams))


def topic_is_specific_enough_to_match_loosely(topic: str) -> bool:
    return len(normalize_topic_key(topic)) >= 4


def topic_label_is_improvement(canonical: str, incoming: str, proposed: str) -> bool:
    proposed_key = normalize_topic_key(proposed)
    canonical_key = normalize_topic_key(canonical)
    if not proposed_key or proposed_key == canonical_key or len(proposed) > 80:
        return False
    if proposed_key in canonical_key or len(proposed_key) < len(canonical_key):
        return False
    return topic_similarity(proposed, canonical) >= 0.30 and topic_similarity(proposed, incoming) >= 0.30


def topic_looks_like_one_question(topic: str) -> bool:
    return len(normalize_topic_key(topic)) > 24


def _topic_bigrams(topic: str) -> set[str]:
    characters = tuple(normalize_topic_key(topic))
    if len(characters) == 1:
        return {characters[0]}
    return {"".join(characters[index : index + 2]) for index in range(len(characters) - 1)}


def normalize_memory_key(key: str, content: str) -> str:
    """Build a stable order-independent key when a topic label is unavailable."""
    candidate = "".join(_simple_lower_character(char) for char in (key.strip() or content))
    words: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            words.append("".join(current))
            current.clear()

    for character in candidate:
        name = unicodedata.name(character, "")
        if name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")):
            flush()
            words.append(character)
        elif unicodedata.category(character)[0] == "L" or unicodedata.category(character) == "Nd":
            current.append(character)
        else:
            flush()
    flush()
    result = "-".join(sorted(set(words)))
    return result[:200]


def memory_item_key(topic: str, content: str) -> str:
    """Use the readable topic as identity, falling back to content tokens."""
    return normalize_topic_key(topic) or normalize_memory_key(topic, content)


def redact_sensitive_memory(content: str) -> tuple[str, bool]:
    """Redact credentials and high-confidence identity numbers before storage."""
    redacted = content
    for pattern in _SENSITIVE_PATTERNS:
        redacted = pattern.sub(MEMORY_REDACTED_PLACEHOLDER, redacted)
    return redacted, redacted != content


def is_mostly_redacted_memory(content: str) -> bool:
    remaining = content.replace(MEMORY_REDACTED_PLACEHOLDER, "").strip()
    return len(remaining) < 6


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
    "MEMORY_REDACTED_PLACEHOLDER",
    "MEMORY_ORIGIN_EXPLICIT",
    "MEMORY_ORIGIN_EXTRACTED",
    "MEMORY_ORIGIN_MANUAL",
    "MEMORY_STATUS_ACTIVE",
    "MEMORY_STATUS_ARCHIVED",
    "MEMORY_STATUS_PENDING",
    "MEMORY_STATUS_SUPERSEDED",
    "MEMORY_WRITE_EXPLICIT_ONLY",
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
    "MemorySettings",
    "MemoryTombstone",
    "MemoryTopicStat",
    "MemoryTopicView",
    "MemoryDocAffinity",
    "MemoryDocView",
    "memory_fingerprint",
    "memory_item_key",
    "normalize_memory_key",
    "normalize_memory_for_match",
    "normalize_topic_key",
    "topic_similarity",
    "topic_is_specific_enough_to_match_loosely",
    "topic_label_is_improvement",
    "topic_looks_like_one_question",
    "sanitize_memory_content",
    "sanitize_memory_topic",
    "redact_sensitive_memory",
    "is_mostly_redacted_memory",
]
