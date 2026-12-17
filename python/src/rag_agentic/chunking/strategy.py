"""Chunker profiling, strategy selection, and output validation.

Ports the orchestration and document-profile logic from Go's chunker
``strategy.go``, ``profiler.go``, ``patterns.go``, ``fenced_code.go``, and
``validator.go``. The heading and heuristic splitters are separate tiers and
can be added without changing these shared contracts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import re
from collections.abc import Sequence

from rag_agentic.chunking.token_budget import (
    LANG_CHINESE,
    LANG_ENGLISH,
    LANG_GERMAN,
    LANG_MIXED,
    Chunk,
    TokenBudgetConfig,
    detect_language,
    token_rune_budget,
    enforce_chunk_budget,
)

STRATEGY_AUTO = "auto"
STRATEGY_HEADING = "heading"
STRATEGY_HEURISTIC = "heuristic"
STRATEGY_RECURSIVE = "recursive"
STRATEGY_LEGACY = "legacy"

TIER_HEADING = "heading"
TIER_HEURISTIC = "heuristic"
TIER_LEGACY = "legacy"

DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_SEPARATORS = ("\n\n", "\n", "。")


@dataclass(frozen=True)
class SplitterConfig(TokenBudgetConfig):
    chunk_size: int = 0
    chunk_overlap: int = 0
    separators: tuple[str, ...] = ()
    strategy: str = ""


def default_config() -> SplitterConfig:
    """Return the Go chunker's public default configuration."""
    return SplitterConfig(
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        separators=DEFAULT_SEPARATORS,
    )


@dataclass(frozen=True)
class DocProfile:
    total_chars: int = 0
    total_lines: int = 0
    avg_line_len: float = 0.0
    std_line_len: float = 0.0
    md_heading_counts: dict[int, int] = field(default_factory=dict)
    md_heading_total: int = 0
    numbered_section_count: int = 0
    all_caps_short_line_count: int = 0
    blank_paragraph_breaks: int = 0
    form_feed_count: int = 0
    visual_sep_count: int = 0
    german_chapter_count: int = 0
    english_chapter_count: int = 0
    chinese_chapter_count: int = 0
    repeated_footer_count: int = 0
    has_tables: bool = False
    has_code: bool = False
    code_ratio: float = 0.0
    detected_langs: tuple[str, ...] = ()

    def heading_density(self) -> float:
        return self.md_heading_total / self.total_lines if self.total_lines else 0.0

    def dominant_heading_level(self) -> int:
        if not self.md_heading_total:
            return 0
        for level in range(1, 7):
            if self.md_heading_counts.get(level, 0) >= 3:
                return level
        for level in range(6, 0, -1):
            if self.md_heading_counts.get(level, 0) > 0:
                return level
        return 0

    def heuristic_marker_total(self) -> int:
        return (
            self.numbered_section_count
            + self.german_chapter_count
            + self.english_chapter_count
            + self.chinese_chapter_count
            + self.all_caps_short_line_count
            + self.visual_sep_count
            + self.form_feed_count
        )


@dataclass(frozen=True)
class TierRejection:
    tier: str
    reason: str


@dataclass(frozen=True)
class Diagnostics:
    selected_tier: str = TIER_LEGACY
    tier_chain: tuple[str, ...] = ()
    rejected: tuple[TierRejection, ...] = ()
    profile: DocProfile | None = None


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    reason: str = ""


_MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.+?)(?:[ \t]+#+)?\s*$")
_NUMBERED_SECTION = re.compile(
    r"^[ \t]*(?:\d+(?:\.\d+){1,3}\.?|(?:\d+|[IVX]{1,5})\.)[ \t]+\S.{0,200}$"
)
_ALL_CAPS_HEADING = re.compile(r"^[ \t]*([A-ZÄÖÜ][A-ZÄÖÜ \-]{3,80}):?\s*$")
_VISUAL_SEPARATOR = re.compile(r"^[ \t]*(?:-{3,}|={3,}|\*{3,}|_{3,})[ \t]*$")
_PAGE_FOOTER = re.compile(r"^[ \t]*(?:Seite|Page|页码?)\s+\d+(?:\s*(?:von|of|/)\s*\d+)?[ \t]*$", re.I)
_GERMAN_CHAPTER = re.compile(r"^[ \t]*(?:Kapitel|Abschnitt|Teil)\s+(?:[0-9]+|[IVX]{1,5})[\.: ].{0,200}$")
_ENGLISH_CHAPTER = re.compile(r"^[ \t]*(?:Chapter|Section|Part)\s+(?:[0-9]+|[IVX]{1,5})[\.: ].{0,200}$")
_CHINESE_CHAPTER = re.compile(r"^[ \t]*第[ \t]*[一二三四五六七八九十百千零〇0-9]+[ \t]*(?:章|节|節|部分|篇)[ \t]?.{0,200}$")


class _MarkdownFence:
    def __init__(self) -> None:
        self.marker = ""
        self.length = 0

    def consume(self, raw_line: str) -> tuple[bool, bool]:
        """Return whether line is code and whether it opens/closes a fence."""
        inside = self.length > 0
        line = raw_line.removesuffix("\r")
        indent = len(line) - len(line.lstrip(" "))
        if indent > 3 or indent == len(line):
            return inside, False
        line = line[indent:]
        marker = line[0]
        if marker not in "`~":
            return inside, False
        length = len(line) - len(line.lstrip(marker))
        if length < 3:
            return inside, False
        rest = line[length:]
        if inside:
            if marker == self.marker and length >= self.length and not rest.strip(" \t"):
                self.marker, self.length = "", 0
                return True, True
            return True, False
        if marker == "`" and "`" in rest:
            return False, False
        self.marker, self.length = marker, length
        return True, True


def profile_document(text: str) -> DocProfile:
    """Collect one-pass structural, code, and language signals."""
    if not text:
        return DocProfile()

    heading_counts: dict[int, int] = {}
    total_lines = line_count = 0
    average = squared_deviations = 0.0
    form_feed_count = text.count("\f")
    numbered = all_caps = visual = german = english = chinese = footer = 0
    has_tables = has_code = False
    code_chars = 0
    fence = _MarkdownFence()

    for line in text.split("\n"):
        total_lines += 1
        trimmed = line.strip()
        code, delimiter = fence.consume(line)
        if code:
            has_code = True
            if not delimiter:
                code_chars += len(line)
            continue

        length = float(len(line))
        line_count += 1
        delta = length - average
        average += delta / line_count
        squared_deviations += delta * (length - average)

        heading = _MARKDOWN_HEADING.fullmatch(line)
        if heading:
            level = len(heading.group(1))
            if 1 <= level <= 6:
                heading_counts[level] = heading_counts.get(level, 0) + 1
                continue
        numbered += bool(_NUMBERED_SECTION.fullmatch(line))
        german += bool(_GERMAN_CHAPTER.fullmatch(line))
        english += bool(_ENGLISH_CHAPTER.fullmatch(line))
        chinese += bool(_CHINESE_CHAPTER.fullmatch(line))
        all_caps += bool(_ALL_CAPS_HEADING.fullmatch(line))
        visual += bool(_VISUAL_SEPARATOR.fullmatch(line))
        footer += bool(_PAGE_FOOTER.fullmatch(line))
        has_tables = has_tables or (trimmed.startswith("|") and trimmed.endswith("|"))

    std_line_len = math.sqrt(squared_deviations / line_count) if line_count else 0.0
    code_ratio = code_chars / len(text) if text else 0.0
    sample = text.encode("utf-8")[:4096].decode("utf-8", errors="ignore")
    language = detect_language(sample)
    detected = (LANG_ENGLISH, LANG_GERMAN, LANG_CHINESE) if language == LANG_MIXED else (language,)
    return DocProfile(
        total_chars=len(text),
        total_lines=total_lines,
        avg_line_len=average,
        std_line_len=std_line_len,
        md_heading_counts=heading_counts,
        md_heading_total=sum(heading_counts.values()),
        numbered_section_count=numbered,
        all_caps_short_line_count=all_caps,
        blank_paragraph_breaks=text.count("\n\n\n"),
        form_feed_count=form_feed_count,
        visual_sep_count=visual,
        german_chapter_count=german,
        english_chapter_count=english,
        chinese_chapter_count=chinese,
        repeated_footer_count=footer,
        has_tables=has_tables,
        has_code=has_code,
        code_ratio=code_ratio,
        detected_langs=detected,
    )


def select_strategy(profile: DocProfile | None) -> tuple[str, ...]:
    """Return heading/heuristic candidates followed by mandatory legacy."""
    if profile is None:
        return (TIER_LEGACY,)
    chain: list[str] = []
    if (
        profile.md_heading_total >= 3
        and profile.heading_density() > 0.005
        and profile.dominant_heading_level() > 0
    ):
        chain.append(TIER_HEADING)
    if (
        profile.heuristic_marker_total() >= 5
        or profile.form_feed_count > 0
        or profile.german_chapter_count
        + profile.english_chapter_count
        + profile.chinese_chapter_count
        > 0
    ):
        chain.append(TIER_HEURISTIC)
    chain.append(TIER_LEGACY)
    return tuple(chain)


def resolve_chain_with_profile(
    text: str, config: SplitterConfig
) -> tuple[tuple[str, ...], DocProfile | None]:
    """Resolve explicit strategies without profiling; auto profiles once."""
    if config.strategy == STRATEGY_HEADING:
        return (TIER_HEADING, TIER_LEGACY), None
    if config.strategy == STRATEGY_HEURISTIC:
        return (TIER_HEURISTIC, TIER_LEGACY), None
    if config.strategy in (STRATEGY_RECURSIVE, STRATEGY_LEGACY, ""):
        return (TIER_LEGACY,), None
    profile = profile_document(text)
    return select_strategy(profile), profile


def validate_chunks(
    chunks: Sequence[Chunk], total_chars: int, chunk_size: int
) -> ValidationResult:
    """Reject clearly broken output so the strategy chain can fall back."""
    if not chunks:
        return ValidationResult(False, "no chunks produced")
    lengths = [len(chunk.content) for chunk in chunks]
    if len(chunks) == 1 and total_chars > 2 * chunk_size:
        return ValidationResult(False, "single chunk for large document")
    tiny_count = sum(length < 50 for length in lengths[:-1])
    if tiny_count > len(chunks) // 4 and tiny_count > 2:
        return ValidationResult(False, "too many tiny chunks")
    if max(lengths) < chunk_size // 4 and total_chars > chunk_size:
        return ValidationResult(False, "all chunks far below target size")
    if chunk_size > 0 and max(lengths) > 2 * chunk_size:
        return ValidationResult(False, "chunk exceeds 2x target size")
    return ValidationResult(True)


def split_with_diagnostics(
    text: str, config: SplitterConfig
) -> tuple[list[Chunk], Diagnostics]:
    """Run adaptive tiers, retaining rejection reasons for preview surfaces."""
    if not text:
        return [], Diagnostics()
    config = ensure_defaults(config)
    chain, profile = resolve_chain_with_profile(text, config)
    budget = token_rune_budget(config)
    rejections: list[TierRejection] = []
    last_legacy: list[Chunk] | None = None
    for tier in chain:
        if tier == TIER_HEADING:
            from rag_agentic.chunking.heading_splitter import split_by_headings

            chunks = split_by_headings(text, config, profile)
        elif tier == TIER_HEURISTIC:
            from rag_agentic.chunking.heuristic_splitter import split_by_heuristics

            chunks = split_by_heuristics(text, config)
        elif tier == TIER_LEGACY:
            from rag_agentic.chunking.legacy_splitter import split_text

            chunks = split_text(text, config)
        else:
            chunks = []
        if budget > 0:
            chunks = enforce_chunk_budget(chunks, budget)
        validation = validate_chunks(chunks, len(text), config.chunk_size)
        if validation.ok:
            return chunks, Diagnostics(tier, chain, tuple(rejections), profile)
        rejections.append(TierRejection(tier, validation.reason))
        if tier == TIER_LEGACY:
            last_legacy = chunks
    if last_legacy is not None:
        return last_legacy, Diagnostics(TIER_LEGACY, chain, tuple(rejections), profile)
    from rag_agentic.chunking.legacy_splitter import split_text

    return split_text(text, config), Diagnostics(TIER_LEGACY, chain, tuple(rejections), profile)


def split(text: str, config: SplitterConfig) -> list[Chunk]:
    """Run the configured splitter chain without allocating diagnostics."""
    if not text:
        return []
    config = ensure_defaults(config)
    chain, profile = resolve_chain_with_profile(text, config)
    budget = token_rune_budget(config)
    last_legacy: list[Chunk] | None = None
    for tier in chain:
        if tier == TIER_HEADING:
            from rag_agentic.chunking.heading_splitter import split_by_headings

            chunks = split_by_headings(text, config, profile)
        elif tier == TIER_HEURISTIC:
            from rag_agentic.chunking.heuristic_splitter import split_by_heuristics

            chunks = split_by_heuristics(text, config)
        elif tier == TIER_LEGACY:
            from rag_agentic.chunking.legacy_splitter import split_text

            chunks = split_text(text, config)
        else:
            chunks = []
        if budget > 0:
            chunks = enforce_chunk_budget(chunks, budget)
        if validate_chunks(chunks, len(text), config.chunk_size).ok:
            return chunks
        if tier == TIER_LEGACY:
            last_legacy = chunks
    if last_legacy is not None:
        return last_legacy
    from rag_agentic.chunking.legacy_splitter import split_text

    return split_text(text, config)


def normalize_line_endings(text: str) -> str:
    """Normalize CRLF and lone CR to LF before position-based chunking."""
    return text.replace("\r\n", "\n").replace("\r", "\n") if "\r" in text else text


def ensure_defaults(config: SplitterConfig) -> SplitterConfig:
    """Apply chunking defaults, token-limit clamp, and overlap safety cap."""
    size_unset = config.chunk_size <= 0
    size = DEFAULT_CHUNK_SIZE if size_unset else config.chunk_size
    overlap = config.chunk_overlap
    if overlap < 0 or (overlap == 0 and size_unset):
        overlap = DEFAULT_CHUNK_OVERLAP
    separators = config.separators or DEFAULT_SEPARATORS
    if config.token_limit > 0:
        budget = token_rune_budget(config)
        if 0 < budget < size:
            size = budget
    if overlap > size // 2 and size > 0:
        overlap = size // 2
    return replace(config, chunk_size=size, chunk_overlap=overlap, separators=separators)


def normalize_splitter_config(config: SplitterConfig) -> SplitterConfig:
    """Apply base ingestion defaults without strategy-only clamping."""
    size_unset = config.chunk_size <= 0
    size = DEFAULT_CHUNK_SIZE if size_unset else config.chunk_size
    overlap = config.chunk_overlap
    if overlap < 0 or (overlap == 0 and size_unset):
        overlap = DEFAULT_CHUNK_OVERLAP
    return replace(
        config,
        chunk_size=size,
        chunk_overlap=overlap,
        separators=config.separators or DEFAULT_SEPARATORS,
    )


def derive_parent_child_configs(
    base: SplitterConfig, parent_size: int, child_size: int
) -> tuple[SplitterConfig, SplitterConfig]:
    """Derive parent/child settings; token limits apply only to children."""
    parent_size = parent_size if parent_size > 0 else 4096
    child_size = child_size if child_size > 0 else 384
    parent = SplitterConfig(
        chunk_size=parent_size,
        chunk_overlap=base.chunk_overlap,
        separators=base.separators,
        strategy=base.strategy,
        languages=base.languages,
    )
    child = SplitterConfig(
        chunk_size=child_size,
        chunk_overlap=child_size // 5,
        separators=base.separators,
        strategy=base.strategy,
        token_limit=base.token_limit,
        languages=base.languages,
    )
    return parent, child


def merge_breadcrumbs(parent: str, child: str) -> str:
    """Join heading breadcrumbs and remove one duplicate seam line."""
    if not parent:
        return child
    if not child:
        return parent
    parent_lines = parent.split("\n")
    child_lines = child.split("\n")
    if parent_lines and child_lines and parent_lines[-1].strip() == child_lines[0].strip():
        child_lines = child_lines[1:]
    if not child_lines:
        return parent
    return parent + "\n" + "\n".join(child_lines)


__all__ = [
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_CHUNK_SIZE",
    "Diagnostics",
    "DocProfile",
    "SplitterConfig",
    "TierRejection",
    "ValidationResult",
    "derive_parent_child_configs",
    "default_config",
    "ensure_defaults",
    "merge_breadcrumbs",
    "normalize_line_endings",
    "normalize_splitter_config",
    "profile_document",
    "resolve_chain_with_profile",
    "select_strategy",
    "split",
    "split_with_diagnostics",
    "validate_chunks",
]
