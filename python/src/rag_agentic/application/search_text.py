"""Token helpers shared by retrieval, reranking and chat history matching.

Ports ``TokenizeSimple`` and ``TokenOverlapRatio`` from Tencent/WeKnora's
``internal/searchutil/textutil.go`` (see LICENSE).
"""

from __future__ import annotations

import unicodedata

import jieba


def tokenize_simple(text: str) -> set[str]:
    """Tokenize English by whitespace and Han text with Jieba search mode."""
    text = _simple_lower(_trim_go_space(text))
    if not text:
        return set()
    words = (
        jieba.cut_for_search(text, HMM=True)
        if any(_is_han(character) for character in text)
        else _split_go_fields(text)
    )
    return {
        word
        for raw_word in words
        if (word := _trim_go_space(raw_word))
        and len(word) > 1
        and not _is_all_punctuation_or_space(word)
    }


def _simple_lower(text: str) -> str:
    """Match Go ``strings.ToLower``'s context-free, one-rune mappings."""
    # Calling lower() on the whole string applies Python's contextual final
    # sigma rule and full multi-rune mappings. Go uses Unicode's simple mapping
    # for each rune; U+0130 has the simple mapping U+0069.
    return "".join(
        "i" if character == "\u0130" else character.lower()
        for character in text
    )


def _is_go_space(character: str) -> bool:
    return character in "\t\n\v\f\r\x85" or unicodedata.category(character) in {
        "Zs",
        "Zl",
        "Zp",
    }


def _trim_go_space(text: str) -> str:
    start = 0
    end = len(text)
    while start < end and _is_go_space(text[start]):
        start += 1
    while end > start and _is_go_space(text[end - 1]):
        end -= 1
    return text[start:end]


def _split_go_fields(text: str) -> list[str]:
    fields: list[str] = []
    start: int | None = None
    for index, character in enumerate(text):
        if _is_go_space(character):
            if start is not None:
                fields.append(text[start:index])
                start = None
        elif start is None:
            start = index
    if start is not None:
        fields.append(text[start:])
    return fields


def token_overlap_ratio(left: set[str], right: set[str]) -> float:
    """Return overlap coefficient, shared tokens divided by the smaller set."""
    if not left or not right:
        return 0.0
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    return sum(token in larger for token in smaller) / len(smaller)


def _is_all_punctuation_or_space(text: str) -> bool:
    return all(
        _is_go_space(character)
        or unicodedata.category(character)[0] in {"P", "S", "Z"}
        for character in text
    )


def _is_han(character: str) -> bool:
    if character in {"々", "〇"}:
        return True
    name = unicodedata.name(character, "")
    return "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name


__all__ = ["token_overlap_ratio", "tokenize_simple"]
