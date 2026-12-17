"""Deterministic knowledge-base profile aggregation.

This is the bounded, database-independent stage before the profile LLM call.
It mirrors ``internal/types/knowledgebase_profile.go`` and deliberately works
from metadata and document profiles rather than document bodies.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import unicodedata
from typing import Iterable, Sequence

from rag_agentic.application.document_summary import KnowledgeProfile

MAX_PROFILE_TOPICS = 10
MAX_PROFILE_QUESTIONS = 5
MAX_RAW_TOPICS = 30
MAX_TAGS = 30
MAX_FOLDERS = 20
MAX_SAMPLE_TITLES = 60
MAX_SAMPLE_QUESTIONS = 40
MAX_SAMPLE_DOC_TYPES = 10
MAX_PROFILE_GIST_RUNES = 300
MAX_PROFILE_QUESTION_RUNES = 160


@dataclass(frozen=True, slots=True)
class NamedCount:
    name: str
    count: int


@dataclass(frozen=True, slots=True)
class KnowledgeProfileRow:
    """Lightweight projection for aggregation; content is intentionally absent."""

    id: str
    title: str = ""
    file_name: str = ""
    file_type: str = ""
    folder_path: str = ""
    created_at: datetime | None = None
    profile: KnowledgeProfile | None = None
    tags: tuple[str, ...] = ()

    @property
    def display_title(self) -> str:
        return self.title.strip() or self.file_name.strip()


@dataclass(frozen=True, slots=True)
class KnowledgeBaseProfileStats:
    document_count: int = 0
    profiled_count: int = 0
    file_types: tuple[NamedCount, ...] = ()
    tags: tuple[NamedCount, ...] = ()
    raw_topics: tuple[NamedCount, ...] = ()
    doc_types: tuple[NamedCount, ...] = ()
    folders: tuple[str, ...] = ()
    earliest_at: datetime | None = None
    latest_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class KnowledgeBaseProfileAggregate:
    stats: KnowledgeBaseProfileStats = field(default_factory=KnowledgeBaseProfileStats)
    sample_titles: tuple[str, ...] = ()
    sample_questions: tuple[str, ...] = ()
    sample_gists: tuple[str, ...] = ()
    hash: str = ""

    @property
    def is_empty(self) -> bool:
        return self.stats.document_count == 0


@dataclass(slots=True)
class _TopicBucket:
    display: str
    count: int = 0
    questions: list[str] = field(default_factory=list)


def build_knowledge_base_profile_aggregate(
    rows: Sequence[KnowledgeProfileRow | None],
) -> KnowledgeBaseProfileAggregate:
    """Fold eligible rows into stable counts, bounded samples, and a hash."""
    valid = [row for row in rows if row is not None and row.id]
    if not valid:
        return KnowledgeBaseProfileAggregate(hash=_hash_inputs(()))

    file_types: Counter[str] = Counter()
    tags: Counter[str] = Counter()
    doc_types: dict[str, _TopicBucket] = {}
    topics: dict[str, _TopicBucket] = {}
    topic_order: list[str] = []
    folders: set[str] = set()
    titles: list[str] = []
    gists: list[str] = []
    untopicized_questions: list[str] = []
    fingerprints: list[str] = []
    profiled_count = 0
    earliest: datetime | None = None
    latest: datetime | None = None

    for row in valid:
        file_type = row.file_type.strip().removeprefix(".").lower()
        if file_type:
            file_types[file_type] += 1
        source_tags = sorted(tag.strip() for tag in row.tags if tag.strip())
        normalized_tags = sorted(filter(None, (_collapse(tag) for tag in source_tags)))
        for normalized_tag in normalized_tags:
            if normalized_tag:
                tags[normalized_tag] += 1
        folder = _top_level_folder(row.folder_path)
        if folder:
            folders.add(folder)
        if row.created_at is not None:
            earliest = min(earliest, row.created_at) if earliest else row.created_at
            latest = max(latest, row.created_at) if latest else row.created_at
        title = row.display_title
        if title:
            titles.append(title)

        profile = row.profile
        fingerprint = f"{row.id}|{title}|{','.join(source_tags)}"
        if profile is not None and not _profile_is_empty(profile):
            profiled_count += 1
            fingerprint += (
                f"|{profile.gist}|{','.join(profile.topics)}"
                f"|{profile.doc_type}|{profile.typical_question}"
            )
            gist = _collapse(profile.gist)
            if gist:
                gists.append(gist)
            doc_type = _collapse(profile.doc_type)
            if doc_type:
                key = _topic_key(doc_type)
                if key not in doc_types:
                    doc_types[key] = _TopicBucket(doc_type, 1)
                else:
                    doc_types[key].count += 1
            question = _collapse(profile.typical_question)
            assigned = False
            for topic in profile.topics:
                display = _collapse(topic)
                key = _topic_key(display)
                if not key:
                    continue
                bucket = topics.get(key)
                if bucket is None:
                    bucket = topics[key] = _TopicBucket(display)
                    topic_order.append(key)
                bucket.count += 1
                if question and not assigned:
                    bucket.questions.append(question)
                    assigned = True
            if question and not assigned:
                untopicized_questions.append(question)
        fingerprints.append(fingerprint)

    topic_order.sort(key=lambda key: -topics[key].count)  # stable for equal counts
    raw_topics = tuple(
        NamedCount(topics[key].display, topics[key].count)
        for key in topic_order[:MAX_RAW_TOPICS]
    )
    stats = KnowledgeBaseProfileStats(
        document_count=len(valid),
        profiled_count=profiled_count,
        file_types=tuple(_top_named_counts(file_types)),
        tags=tuple(_top_named_counts(tags, MAX_TAGS)),
        raw_topics=raw_topics,
        doc_types=tuple(
            _top_named_counts(
                {b.display: b.count for b in doc_types.values()}, MAX_SAMPLE_DOC_TYPES
            )
        ),
        folders=tuple(sorted(folders)[:MAX_FOLDERS]),
        earliest_at=earliest,
        latest_at=latest,
    )
    return KnowledgeBaseProfileAggregate(
        stats=stats,
        sample_titles=tuple(_spread_sample(titles, MAX_SAMPLE_TITLES)),
        sample_questions=tuple(
            _round_robin_questions(
                topic_order, topics, untopicized_questions, MAX_SAMPLE_QUESTIONS
            )
        ),
        sample_gists=tuple(_spread_sample(gists, MAX_SAMPLE_TITLES // 3)),
        hash=_hash_inputs(fingerprints),
    )


def normalize_profile_text(value: str, limit: int) -> str:
    """Collapse whitespace and truncate by Unicode code points like Go runes."""
    return _truncate(_collapse(value), limit)


def normalize_knowledge_base_profile(
    gist: str, topics: Iterable[str], questions: Iterable[str]
) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
    """Normalize model fields to the same bounds as the Go profile type."""
    normalized_gist = normalize_profile_text(gist, MAX_PROFILE_GIST_RUNES)
    normalized_topics: list[str] = []
    seen_topics: set[str] = set()
    for topic in topics:
        display = _truncate(_collapse(topic), 40)
        key = _topic_key(display)
        if key and key not in seen_topics:
            seen_topics.add(key)
            normalized_topics.append(display)
            if len(normalized_topics) >= MAX_PROFILE_TOPICS:
                break
    normalized_questions: list[str] = []
    seen_questions: set[str] = set()
    for question in questions:
        value = normalize_profile_text(question, MAX_PROFILE_QUESTION_RUNES)
        key = value.lower()
        if key and key not in seen_questions:
            seen_questions.add(key)
            normalized_questions.append(value)
            if len(normalized_questions) >= MAX_PROFILE_QUESTIONS:
                break
    return normalized_gist, tuple(normalized_topics), tuple(normalized_questions)


def _profile_is_empty(profile: KnowledgeProfile) -> bool:
    return not any(
        (
            profile.gist.strip(),
            profile.topics,
            profile.doc_type.strip(),
            profile.typical_question.strip(),
        )
    )


def _collapse(value: str) -> str:
    return " ".join(value.split())


def _truncate(value: str, limit: int) -> str:
    if limit <= 0 or len(value) <= limit:
        return value
    return value[:limit].strip()


def _topic_key(value: str) -> str:
    text = _collapse(value).lower().strip()
    while text and unicodedata.category(text[-1]).startswith("P"):
        if text[-1] in "#@" and len(text) > 1 and text[-2].isalnum():
            break
        text = text[:-1].strip()
    while text and unicodedata.category(text[0]).startswith("P"):
        if text[0] in "#@" and len(text) > 1 and text[1].isalnum():
            break
        text = text[1:].strip()
    return text


def _top_level_folder(path: str) -> str:
    path = path.strip().strip("/")
    return path.split("/", 1)[0] if path else ""


def _top_named_counts(
    counts: Counter[str] | dict[str, int], limit: int = 0
) -> list[NamedCount]:
    result = [NamedCount(name, count) for name, count in counts.items()]
    result.sort(key=lambda item: (-item.count, item.name))
    return result[:limit] if limit > 0 else result


def _spread_sample(items: Sequence[str], limit: int) -> list[str]:
    if not items or limit <= 0:
        return []
    if len(items) <= limit:
        return list(items)
    return [items[int(index * len(items) / limit)] for index in range(limit)]


def _round_robin_questions(
    order: Sequence[str],
    topics: dict[str, _TopicBucket],
    extra: Sequence[str],
    limit: int,
) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()

    def add(question: str) -> bool:
        key = question.lower()
        if key not in seen:
            seen.add(key)
            result.append(question)
        return len(result) < limit

    round_index = 0
    while True:
        progressed = False
        for key in order:
            questions = topics[key].questions
            if round_index < len(questions):
                progressed = True
                if not add(questions[round_index]):
                    return result
        if not progressed:
            break
        round_index += 1
    for question in extra:
        if not add(question):
            break
    return result


def _hash_inputs(fingerprints: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for fingerprint in sorted(fingerprints):
        digest.update(fingerprint.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "KnowledgeBaseProfileAggregate",
    "KnowledgeBaseProfileStats",
    "KnowledgeProfileRow",
    "MAX_PROFILE_QUESTIONS",
    "MAX_PROFILE_TOPICS",
    "NamedCount",
    "build_knowledge_base_profile_aggregate",
    "normalize_knowledge_base_profile",
    "normalize_profile_text",
]
