"""Deterministic query variants for low-recall keyword retrieval.

Ports the local rewrite helpers in
``internal/application/service/chat_pipeline/query_expansion.go``. Search
execution and its low-recall trigger remain owned by the chat-pipeline unit.
"""

from __future__ import annotations

import re
import unicodedata

import jieba

from rag_agentic.application.search_text import _is_han, _simple_lower


_STOPWORDS = frozenset(
    "的 是 在 了 和 与 或 a an the is are was were be been being have has had "
    "do does did will would could should may might must can to of in for on "
    "with at by from as into through about what how why when where which who "
    "whom whose".split()
)
_QUESTION_WORDS = re.compile(
    r"^(什么是|什么|如何|怎么|怎样|为什么|为何|哪个|哪些|谁|何时|何地|请问|请告诉我|帮我|我想知道|我想了解)"
)
_QUOTED_PHRASES = re.compile(r"[\"'「」『』]([^\"'「」『』]+)[\"'「」『』]")
_DELIMITERS = re.compile(r"[,，;；、。！？!?\s]+")


def expand_query_variants(rewrite_query: str, original_query: str = "") -> list[str]:
    """Generate at most five unique local rewrites in Go's stable order."""
    query = rewrite_query.strip()
    if not query:
        return []

    expansions: list[str] = []
    seen = {_simple_lower(query), _simple_lower(original_query)}

    def add_if_new(value: str) -> None:
        value = value.strip()
        if not value or len(value.encode("utf-8")) < 3:
            return
        key = _simple_lower(value)
        if key not in seen:
            seen.add(key)
            expansions.append(value)

    keywords = _extract_keywords(query)
    if len(keywords) >= 2:
        add_if_new(" ".join(keywords))

    for phrase in _extract_phrases(query):
        add_if_new(phrase)

    for segment in _split_by_delimiters(query):
        if len(segment.encode("utf-8")) > 5:
            add_if_new(segment)

    cleaned = _QUESTION_WORDS.sub("", query).strip()
    if cleaned != query:
        add_if_new(cleaned)

    return expansions[:5]


def _extract_keywords(text: str) -> list[str]:
    return [
        word
        for word in _tokenize(text)
        if _simple_lower(word) not in _STOPWORDS and len(word) > 1
    ]


def _extract_phrases(text: str) -> list[str]:
    return [
        match.group(1)
        for match in _QUOTED_PHRASES.finditer(text)
        if len(match.group(1).encode("utf-8")) > 2
    ]


def _split_by_delimiters(text: str) -> list[str]:
    return [segment for raw in _DELIMITERS.split(text) if (segment := raw.strip())]


def _tokenize(text: str) -> list[str]:
    """Split mixed Han and non-Han runs like Go's unicode/Jieba tokenizer."""
    tokens: list[str] = []
    current: list[str] = []
    current_is_han = False

    def flush() -> None:
        nonlocal current, current_is_han
        if not current:
            return
        value = "".join(current)
        if current_is_han:
            tokens.extend(
                word.strip()
                for word in jieba.cut_for_search(value, HMM=True)
                if word.strip()
            )
        else:
            tokens.append(value)
        current = []
        current_is_han = False

    for character in text:
        is_han = _is_han(character)
        if is_han:
            if current and not current_is_han:
                flush()
            current_is_han = True
            current.append(character)
        elif character.isalpha() or unicodedata.category(character) == "Nd":
            if current and current_is_han:
                flush()
            current_is_han = False
            current.append(character)
        else:
            flush()
    flush()
    return tokens


__all__ = ["expand_query_variants"]
