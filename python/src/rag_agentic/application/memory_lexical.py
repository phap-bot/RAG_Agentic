"""Rank situational memory with the Go backend's local lexical scorer.

Ports ``internal/application/service/memory/lexical.go``. The candidate set is
small, so this stays model-free and avoids vector-store work on chat reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import unicodedata
from typing import Iterable

import jieba

from rag_agentic.application.search_text import _is_han, _simple_lower

MIN_RECALL_SCORE = 0.15
WORD_HIT_WEIGHT = 4.0
BIGRAM_HIT_WEIGHT = 2.0


@dataclass(frozen=True, slots=True)
class LexicalMemoryItem:
    """Fields used by recall ranking, independent of persistence models."""

    content: str
    topic: str = ""
    importance: int = 3
    valid_from: datetime | None = None
    id: str = ""


@dataclass(frozen=True, slots=True)
class _ScoredItem:
    index: int
    score: float
    valid_from: datetime | None


def tokenize_memory_text(text: str) -> tuple[str, ...]:
    """Split Han into ideographs and other text into alphanumeric runs."""
    tokens: list[str] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            tokens.append("".join(current))
            current.clear()

    for character in _simple_lower(text):
        if _is_han(character):
            flush()
            tokens.append(character)
        elif character.isalpha() or unicodedata.category(character) == "Nd":
            current.append(character)
        else:
            flush()
    flush()
    return tuple(tokens)


def _han_segments(text: str) -> tuple[str, ...]:
    segments: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if not run:
            return
        value = "".join(run)
        words = [word for word in jieba.cut(value, HMM=True) if len(word) >= 2]
        segments.extend(words or ([value] if len(value) >= 2 else []))
        run.clear()

    for character in text:
        if _is_han(character):
            run.append(character)
        else:
            flush()
    flush()
    return tuple(segments)


def _word_pairs(segment: str) -> tuple[str, ...]:
    return tuple(segment[index : index + 2] for index in range(len(segment) - 1))


def _unigram_weight(token: str) -> float:
    return 0.5 if len(token) == 1 and _is_han(token) else 1.0


def _timestamp_key(value: datetime | None) -> datetime:
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _features(text: str) -> tuple[set[str], set[str], set[str]]:
    words: set[str] = set()
    bigrams: set[str] = set()
    unigrams = set(tokenize_memory_text(text))
    for segment in _han_segments(text):
        words.add(segment)
        bigrams.update(_word_pairs(segment))
    return words, bigrams, unigrams


def _score_items(
    query: str, items: tuple[LexicalMemoryItem | None, ...]
) -> list[_ScoredItem]:
    query_tokens = tokenize_memory_text(query)
    if not query_tokens or not items:
        return []

    query_words, query_bigrams, _ = _features(query)
    query_unigrams = {
        token
        for token in query_tokens
        if len(token) >= 2 or (len(token) == 1 and _is_han(token))
    }
    if not query_unigrams and not query_bigrams:
        return []

    denominator = (
        len(query_words) * WORD_HIT_WEIGHT
        + len(query_bigrams) * BIGRAM_HIT_WEIGHT
        + sum(_unigram_weight(token) for token in query_unigrams)
    )
    if denominator == 0:
        return []

    scored: list[_ScoredItem] = []
    for index, item in enumerate(items):
        if item is None:
            continue
        item_words: set[str] = set()
        item_bigrams: set[str] = set()
        item_unigrams: set[str] = set()
        # Keep content and topic separate so features cannot cross the field boundary.
        for value in (item.content, item.topic):
            words, bigrams, unigrams = _features(value)
            item_words.update(words)
            item_bigrams.update(bigrams)
            item_unigrams.update(unigrams)

        hits = (
            len(query_words & item_words) * WORD_HIT_WEIGHT
            + len(query_bigrams & item_bigrams) * BIGRAM_HIT_WEIGHT
            + sum(_unigram_weight(token) for token in query_unigrams & item_unigrams)
        )
        if hits:
            scored.append(
                _ScoredItem(
                    index=index,
                    score=hits / denominator + 0.01 * item.importance,
                    valid_from=item.valid_from,
                )
            )

    # Python's sort is stable, preserving candidate order when score/date tie.
    scored.sort(key=lambda entry: entry.score, reverse=True)
    # Sort equal-score groups by newest timestamp, retaining order for equal dates.
    ordered: list[_ScoredItem] = []
    start = 0
    while start < len(scored):
        end = start + 1
        while end < len(scored) and scored[end].score == scored[start].score:
            end += 1
        ordered.extend(
            sorted(
                scored[start:end],
                key=lambda entry: _timestamp_key(entry.valid_from),
                reverse=True,
            )
        )
        start = end
    return ordered


def lexical_ranking(
    query: str, items: Iterable[LexicalMemoryItem | None]
) -> list[int]:
    """Return candidate indexes above the lexical relevance floor."""
    candidates = tuple(items)
    return [
        entry.index
        for entry in _score_items(query, candidates)
        if entry.score >= MIN_RECALL_SCORE
    ]


def select_recall_items(
    query: str,
    items: Iterable[LexicalMemoryItem | None],
    *,
    max_items: int,
    rune_budget: int,
) -> list[LexicalMemoryItem]:
    """Take ranked memories within count and content rune budgets."""
    if max_items <= 0 or rune_budget < 0:
        return []
    candidates = tuple(items)
    selected: list[LexicalMemoryItem] = []
    used = 0
    for index in lexical_ranking(query, candidates):
        if len(selected) >= max_items:
            break
        item = candidates[index]
        if item is None:
            continue
        cost = len(item.content) + 3
        if used + cost > rune_budget:
            continue
        selected.append(item)
        used += cost
    return selected


def select_resident_interests(
    query: str,
    interests: Iterable[LexicalMemoryItem | None],
    *,
    max_items: int,
) -> tuple[list[LexicalMemoryItem], list[LexicalMemoryItem]]:
    """Prioritize relevant interests, then fill from repository order.

    The first returned list is injected into resident context. The second is
    the subset actually relevant to the current query and suitable for UI
    recall reporting.
    """
    candidates = tuple(interests)
    if max_items <= 0:
        return [], []

    relevant_indexes = lexical_ranking(query, candidates)
    selected_indexes: list[int] = []
    for index in relevant_indexes:
        if len(selected_indexes) >= max_items:
            break
        selected_indexes.append(index)
    relevant = [candidates[index] for index in selected_indexes]
    selected_set = set(selected_indexes)

    for index, item in enumerate(candidates):
        if len(selected_indexes) >= max_items:
            break
        if item is None or index in selected_set:
            continue
        selected_indexes.append(index)
        selected_set.add(index)
    selected = [candidates[index] for index in selected_indexes]
    return selected, relevant


__all__ = [
    "BIGRAM_HIT_WEIGHT",
    "LexicalMemoryItem",
    "MIN_RECALL_SCORE",
    "WORD_HIT_WEIGHT",
    "lexical_ranking",
    "select_recall_items",
    "select_resident_interests",
    "tokenize_memory_text",
]
