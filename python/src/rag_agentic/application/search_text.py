"""Token helpers shared by retrieval, reranking and chat history matching.

Ports ``TokenizeSimple`` and ``TokenOverlapRatio`` from Tencent/WeKnora's
``internal/searchutil/textutil.go`` (see LICENSE).
"""

from __future__ import annotations

import unicodedata

import jieba


def tokenize_simple(text: str) -> set[str]:
    """Tokenize English by whitespace and Han text with Jieba search mode."""
    text = text.strip().lower()
    if not text:
        return set()
    words = (
        jieba.cut_for_search(text, HMM=True)
        if any(_is_han(character) for character in text)
        else text.split()
    )
    return {
        word
        for raw_word in words
        if (word := raw_word.strip())
        and len(word) > 1
        and not _is_all_punctuation_or_space(word)
    }


def token_overlap_ratio(left: set[str], right: set[str]) -> float:
    """Return overlap coefficient, shared tokens divided by the smaller set."""
    if not left or not right:
        return 0.0
    smaller, larger = (left, right) if len(left) <= len(right) else (right, left)
    return sum(token in larger for token in smaller) / len(smaller)


def _is_all_punctuation_or_space(text: str) -> bool:
    return all(
        character.isspace()
        or unicodedata.category(character)[0] in {"P", "S", "Z"}
        for character in text
    )


def _is_han(character: str) -> bool:
    if character in {"々", "〇"}:
        return True
    name = unicodedata.name(character, "")
    return "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name


__all__ = ["token_overlap_ratio", "tokenize_simple"]
