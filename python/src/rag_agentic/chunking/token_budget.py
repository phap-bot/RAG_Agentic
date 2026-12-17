"""Language-aware token estimates and hard chunk-budget enforcement.

Ports ``internal/infrastructure/chunker/tokens.go`` and the explicit budget
logic in ``budget.go``. Counts and offsets use Unicode code points (Go runes),
and source spans exclude synthetic context prefixes.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

LANG_ENGLISH = "en"
LANG_GERMAN = "de"
LANG_CHINESE = "zh"
LANG_MIXED = "mixed"

_CHARS_PER_TOKEN = {
    LANG_ENGLISH: 4.0,
    LANG_GERMAN: 4.5,
    LANG_CHINESE: 1.7,
    LANG_MIXED: 3.0,
}


@dataclass(frozen=True)
class TokenBudgetConfig:
    token_limit: int = 0
    languages: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitUnit:
    text: str
    start: int
    end: int


@dataclass(frozen=True)
class Chunk:
    content: str
    context_header: str = ""
    seq: int = 0
    start: int = 0
    end: int = 0

    def embedding_content(self) -> str:
        """Return the embedding input, matching Go's trimmed body semantics."""
        body = self.content.strip()
        if not self.context_header:
            return body
        return f"{self.context_header}\n\n{body}"


def approx_token_count(text: str, language: str) -> int:
    """Return a conservative token estimate for a string."""
    return approx_token_count_from_rune_len(len(text), language)


def approx_token_count_from_rune_len(rune_length: int, language: str) -> int:
    """Allocation-free equivalent for callers that already counted runes."""
    if rune_length <= 0:
        return 0
    ratio = _CHARS_PER_TOKEN.get(language, _CHARS_PER_TOKEN[LANG_MIXED])
    return max(1, int(rune_length / ratio + 0.5))


def chars_for_token_limit(tokens: int, language: str) -> int:
    """Convert token limit to a character budget with Go's 10% safety margin."""
    if tokens <= 0:
        return 0
    ratio = _CHARS_PER_TOKEN.get(language, _CHARS_PER_TOKEN[LANG_MIXED])
    return int(tokens * ratio * 0.9)


def detect_language(text: str) -> str:
    """Coarsely classify CJK, German, English, or mixed text for budgeting."""
    if not text:
        return LANG_MIXED
    cjk = latin = umlaut = 0
    for character in text:
        codepoint = ord(character)
        if _is_cjk(codepoint):
            cjk += 1
        elif character in "äöüÄÖÜß":
            umlaut += 1
            latin += 1
        elif "a" <= character <= "z" or "A" <= character <= "Z":
            latin += 1

    total = cjk + latin
    if total == 0:
        return LANG_MIXED
    cjk_ratio = cjk / total
    latin_ratio = latin / total
    if cjk_ratio >= 0.15 and latin_ratio >= 0.15:
        return LANG_MIXED
    if cjk_ratio > 0.3:
        return LANG_CHINESE
    if umlaut or _has_german_words(text):
        return LANG_GERMAN
    return LANG_ENGLISH


def _is_cjk(codepoint: int) -> bool:
    return (
        0x3400 <= codepoint <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= codepoint <= 0x9FFF  # Unified ideographs
        or 0xF900 <= codepoint <= 0xFAFF  # Compatibility ideographs
        or 0x20000 <= codepoint <= 0x323AF  # Supplementary ideographs
        or 0x1100 <= codepoint <= 0x11FF  # Hangul Jamo
        or 0x3130 <= codepoint <= 0x318F  # Hangul compatibility jamo
        or 0xA960 <= codepoint <= 0xA97F
        or 0xAC00 <= codepoint <= 0xD7FF  # Hangul syllables and jamo
        or 0x3040 <= codepoint <= 0x309F  # Hiragana
        or 0x30A0 <= codepoint <= 0x30FF  # Katakana
        or 0x31F0 <= codepoint <= 0x31FF
        or 0xFF66 <= codepoint <= 0xFF9D  # Half-width Katakana
        or 0x1B000 <= codepoint <= 0x1B16F
    )


def _has_german_words(text: str) -> bool:
    sample = text.encode("utf-8")[:512].decode("utf-8", errors="ignore").lower()
    return any(
        word in sample
        for word in (" der ", " die ", " das ", " und ", " ist ", " nicht ", " mit ", " auf ")
    )


def token_budget_language(config: TokenBudgetConfig) -> str:
    """Use the configured language hint, never a document-level guess."""
    return config.languages[0] if config.languages else LANG_MIXED


def token_rune_budget(config: TokenBudgetConfig) -> int:
    """Convert a positive token limit to its conservative code-point budget."""
    if config.token_limit <= 0:
        return 0
    return chars_for_token_limit(config.token_limit, token_budget_language(config))


def split_oversize_units(units: list[SplitUnit], limit: int) -> list[SplitUnit]:
    """Hard-split source-backed units while preserving every source offset."""
    if limit <= 0:
        return units
    output: list[SplitUnit] = []
    for unit in units:
        if len(unit.text) <= limit:
            output.append(unit)
            continue
        offset = 0
        while offset < len(unit.text):
            end = _rune_split_end(unit.text, offset, limit)
            output.append(
                SplitUnit(
                    text=unit.text[offset:end],
                    start=unit.start + offset,
                    end=unit.start + end,
                )
            )
            offset = end
    return output


def enforce_chunk_budget(chunks: list[Chunk], budget: int) -> list[Chunk]:
    """Split oversized chunks so stored and embedded text fit ``budget``.

    Context headers and synthetic prefixes are discarded only when they leave
    no room for source text. Returned source spans continue to point into the
    original body, not into synthetic prefixes.
    """
    if budget <= 0 or not chunks:
        return chunks

    output: list[Chunk] = []
    for chunk in chunks:
        content = chunk.content
        header_length = len(chunk.context_header)
        overhead = header_length + (2 if header_length else 0)
        span_length = chunk.end - chunk.start
        if span_length <= 0:
            prefix_length = len(content)
        else:
            prefix_length = max(0, len(content) - span_length)

        if overhead + len(content) <= budget:
            output.append(replace(chunk, seq=len(output)))
            continue

        keep_prefix = prefix_length > 0
        if overhead + prefix_length >= budget:
            chunk = replace(chunk, context_header="")
            overhead = 0
        if overhead + prefix_length >= budget:
            keep_prefix = False

        body_budget = budget - overhead - (prefix_length if keep_prefix else 0)
        if body_budget <= 0:
            chunk = replace(chunk, context_header="")
            body_budget = budget - (prefix_length if keep_prefix else 0)
            if body_budget <= 0:
                keep_prefix = False
                body_budget = budget

        body = content[prefix_length:]
        prefix = content[:prefix_length] if keep_prefix else ""
        offset = 0
        while offset < len(body):
            end = _rune_split_end(body, offset, body_budget)
            piece = body[offset:end]
            if offset == 0 and prefix:
                piece = prefix + piece
            output.append(
                Chunk(
                    content=piece,
                    context_header=chunk.context_header,
                    seq=len(output),
                    start=chunk.start + offset,
                    end=chunk.start + end,
                )
            )
            offset = end
    return output


def _rune_split_end(text: str, offset: int, limit: int) -> int:
    """Prefer a nearby newline or space within 200 code points of the cap."""
    end = offset + limit
    if end >= len(text):
        return len(text)
    for index in range(end - 1, max(offset + 1, end - 200), -1):
        if text[index] in "\n ":
            return index + 1
    return end


__all__ = [
    "Chunk",
    "LANG_CHINESE",
    "LANG_ENGLISH",
    "LANG_GERMAN",
    "LANG_MIXED",
    "SplitUnit",
    "TokenBudgetConfig",
    "approx_token_count",
    "approx_token_count_from_rune_len",
    "chars_for_token_limit",
    "detect_language",
    "enforce_chunk_budget",
    "split_oversize_units",
    "token_budget_language",
    "token_rune_budget",
]
