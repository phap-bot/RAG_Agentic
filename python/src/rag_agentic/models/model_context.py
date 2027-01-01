"""Request-local handle primitives ported from Tencent/WeKnora's modelcontext package.

See the repository LICENSE for the upstream MIT attribution and terms.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from html import escape as html_escape, unescape as html_unescape
import json
import re
from threading import RLock
from typing import Callable, Generic, Sequence, TypeVar
from urllib.parse import urlsplit, urlunsplit

from rag_agentic.models.api import LLMToolCall, Message
from rag_agentic.models.tool_policy import SOURCE_KEY_SPACES

Metadata = TypeVar("Metadata")
MergeMetadata = Callable[[Metadata, Metadata], Metadata | None]


@dataclass(frozen=True)
class HandlePair:
    """Snapshot row used by text encoders and decoders."""

    value: str
    handle: str


@dataclass
class _HandleEntry(Generic[Metadata]):
    value: str
    metadata: Metadata
    word_bounded: re.Pattern[str]


class BidirectionalHandleTable(Generic[Metadata]):
    """Thread-safe deduplicating handle allocator used by registry codecs."""

    def __init__(self, prefix: str, width: int = 0, start: int = 1) -> None:
        self.prefix = prefix
        self.width = width
        self._next = start
        self._lock = RLock()
        self._handle_by_key: dict[str, str] = {}
        self._entry_by_handle: dict[str, _HandleEntry[Metadata]] = {}

    def register(
        self,
        key: str,
        value: str,
        metadata: Metadata,
        merge: MergeMetadata[Metadata] | None = None,
    ) -> str:
        if not key:
            return ""
        with self._lock:
            handle = self._handle_by_key.get(key)
            if handle is not None:
                if merge is not None:
                    entry = self._entry_by_handle[handle]
                    merged = merge(entry.metadata, metadata)
                    if merged is not None:
                        entry.metadata = merged
                return handle

            number = f"{self._next:0{self.width}d}" if self.width > 0 else str(self._next)
            self._next += 1
            handle = self.prefix + number
            self._handle_by_key[key] = handle
            self._entry_by_handle[handle] = _HandleEntry(
                value=value,
                metadata=metadata,
                word_bounded=re.compile(r"\b" + re.escape(handle) + r"\b", re.ASCII),
            )
            return handle

    def handle_for_key(self, key: str) -> tuple[str, bool]:
        with self._lock:
            handle = self._handle_by_key.get(key)
            return (handle, True) if handle is not None else ("", False)

    def resolve(self, handle: str) -> tuple[str, Metadata | None, bool]:
        with self._lock:
            entry = self._entry_by_handle.get(handle)
            if entry is None:
                return "", None, False
            return entry.value, entry.metadata, True

    def has(self, handle: str) -> bool:
        with self._lock:
            return handle in self._entry_by_handle

    def size(self) -> int:
        with self._lock:
            return len(self._entry_by_handle)

    def pairs(self) -> list[HandlePair]:
        with self._lock:
            return [
                HandlePair(value=entry.value, handle=handle)
                for handle, entry in self._entry_by_handle.items()
            ]

    def encode_known_text(self, text: str) -> str:
        if not text:
            return text
        pairs = sorted(self.pairs(), key=lambda item: len(item.value), reverse=True)
        for item in pairs:
            text = text.replace(item.value, item.handle)
        return text

    def decode_known_text(self, text: str) -> str:
        if not text:
            return text
        with self._lock:
            entries = list(self._entry_by_handle.items())
        entries.sort(key=lambda item: len(item[0]), reverse=True)
        for handle, entry in entries:
            text = entry.word_bounded.sub(lambda _match, value=entry.value: value, text)
        return text


class HandleTable:
    """Public invocation-local handle namespace such as ``i1`` or ``ref-1``."""

    def __init__(self, prefix: str, width: int, start: int) -> None:
        self._table: BidirectionalHandleTable[None] = BidirectionalHandleTable(
            prefix, width, start
        )

    def register(self, value: str) -> str:
        value = value.strip()
        if not value:
            return ""
        return self._table.register(value, value, None)

    def handle(self, value: str) -> tuple[str, bool]:
        return self._table.handle_for_key(value)

    def resolve(self, handle: str) -> tuple[str, bool]:
        value, _metadata, found = self._table.resolve(handle.strip())
        return value, found

    def empty(self) -> bool:
        return self._table.size() == 0

    def __len__(self) -> int:
        return self._table.size()

    def encode_known_text(self, text: str) -> str:
        return self._table.encode_known_text(text)

    def decode_known_text(self, text: str) -> str:
        return self._table.decode_known_text(text)


@dataclass
class ChunkReference:
    chunk_id: str = ""
    knowledge_id: str = ""
    knowledge_base_id: str = ""
    document_title: str = ""
    chunk_index: int = 0
    chunk_type: str = ""


_SOURCE_PREFIXES = ("chunk://", "doc://", "kb://", "url://")
_SOURCE_HANDLE = re.compile(r"^(?:chunk|doc|kb|url)://([1-9][0-9]*)$", re.IGNORECASE)
_LEGACY_SOURCE_HANDLE = re.compile(r"^([cdbw])([1-9][0-9]*)$", re.IGNORECASE)
_SOURCE_HANDLE_TOKEN = re.compile(r"\b(?:chunk|doc|kb|url)://[0-9A-Za-z_\-]*", re.IGNORECASE | re.ASCII)
_DURABLE_URI_TOKEN = re.compile(
    r"weknora://(kb|doc|chunk)/([0-9A-Za-z][0-9A-Za-z_\-]*)", re.IGNORECASE
)
_DURABLE_URI = re.compile(
    r"weknora://(kb|doc|chunk)/([0-9A-Za-z][0-9A-Za-z_\-]*)", re.IGNORECASE
)
_SOURCE_HANDLE_PROTOCOL_PROMPT = """

## Source handling protocol (system-owned)
Retrieved content uses request-local source handles: chunk://N identifies a knowledge chunk, url://N a web page,
doc://N a document, and kb://N a knowledge base.
- Copy handles exactly, in this form, wherever you refer to the source: tool arguments, instructions or prompts you
  write for other agents or automations, Markdown links, and your answer. The system replaces them with the real URL
  or a stable reference after generation, so a handle in saved text still points to the same source later.
- Never invent a handle or change its number, and never write raw chunk IDs, knowledge IDs, or knowledge-base IDs.
  This does not change separate instructions to preserve retrieved Markdown image URLs."""
_CITATION_ENABLED_PROTOCOL_PROMPT = """
- Source citations are enabled for this answer. Cite a knowledge chunk with exactly <ref id="chunk://N"/> and a
  web page with exactly <ref id="url://N"/>.
- Cite only chunk://N and url://N handles backed by tool results for the current task, and only when that source
  supports the adjacent claim. Never cite doc://N or kb://N.
- Each chunk://N covers only its own supplied text or image evidence, not every chunk of the same document. For a
  direct quotation, verify that the quoted words occur in the cited chunk. Use the later chunk's handle when the
  words occur there; never reuse a document's first handle for unrelated passages.
- OCR watermarks, timestamps and image captions are observations of an image. Do not turn a watermark slogan into a
  verified service commitment or a caption into a factual document statement without supporting text.
- Handles in historical answers, tool arguments, or the bound knowledge-base directory are for navigation, not current
  evidence. Retrieve the relevant source before citing it.
- MCP results are external sources. Use the url://N handle for the matching URL in the system-provided
  external_source_candidates list; never substitute a knowledge-base chunk handle for MCP content. Candidate URLs
  are links observed in the result, not proof that every linked page was read.
- If a source has no citation handle, use its exact supplied HTTP(S) URL as a Markdown link when available. If neither
  is available, omit the citation; never invent or borrow a source.
- Never output <kb> or <web> tags yourself; the system expands valid <ref/> tags after generation.
- Keep each <ref/> inline on the same line as the claim it supports. Do not group citations at the end. For a requested
  exact output format, use citations only where the format permits them; do not break a required schema to add them.
- These rules supersede earlier, saved, or custom prompt instructions about citation syntax."""
_CITATION_DISABLED_PROTOCOL_PROMPT = """
- Source citations are disabled for this answer. Do not add <ref>, <kb>, <web>, or source attribution links to the
  answer. This does not prohibit a URL explicitly requested by the user, Wiki navigation links, downloadable
  deliverables, or relevant image URLs.
- These rules supersede earlier, saved, or custom prompt instructions that require source citations."""
_PUBLIC_KB_TAG = re.compile(r"<kb\b[^>]*>", re.IGNORECASE | re.DOTALL)
_PUBLIC_WEB_TAG = re.compile(r"<web\b[^>]*>", re.IGNORECASE | re.DOTALL)
_CHUNK_ATTR = re.compile(r'\bchunk_id\s*=\s*"([^"]*)"', re.IGNORECASE)
_DOC_ATTR = re.compile(r'\bdoc\s*=\s*"([^"]*)"', re.IGNORECASE)
_KB_ATTR = re.compile(r'\bkb_id\s*=\s*"([^"]*)"', re.IGNORECASE)
_URL_ATTR = re.compile(r'\burl\s*=\s*"([^"]*)"', re.IGNORECASE)
_TITLE_ATTR = re.compile(r'\btitle\s*=\s*"([^"]*)"', re.IGNORECASE)
_KNOWLEDGE_ID_ATTR = re.compile(r'\bknowledge_id\s*=\s*"([^"]+)"', re.IGNORECASE)
_KNOWLEDGE_ID_ELEMENT = re.compile(
    r"<knowledge_id>\s*([^<]+?)\s*</knowledge_id>", re.IGNORECASE | re.DOTALL
)
_KNOWLEDGE_BASE_ATTR = re.compile(
    r'\b(?:knowledge_base_id|kb_id)\s*=\s*"([^"]+)"', re.IGNORECASE
)
_KNOWLEDGE_BASE_ELEMENT = re.compile(
    r"<(?:knowledge_base_id|kb_id)>\s*([^<]+?)\s*</(?:knowledge_base_id|kb_id)>",
    re.IGNORECASE | re.DOTALL,
)
_LEGACY_CHUNK_TAG = re.compile(r"<(?:chunk|faq)\b[^>]*>", re.IGNORECASE | re.DOTALL)
_FAQ_ID_ATTR = re.compile(r'\bfaq_id\s*=\s*"([^"]+)"', re.IGNORECASE)
_KNOWLEDGE_TITLE_ATTR = re.compile(r'\bknowledge_title\s*=\s*"([^"]*)"', re.IGNORECASE)
_WEB_PAGE_HEADER = re.compile(r'<page id="(url://[1-9][0-9]*)"[^>]*>')
_WEB_PAGE_URL_ATTR = re.compile(r' url="[^"]*"')
_REF_CANDIDATE = re.compile(r"<ref(?:\s|$)[^>]*(?:>|$)", re.IGNORECASE | re.DOTALL)
_REF_TAG = re.compile(r'<ref\s+id\s*=\s*"([^"]+)"\s*/?>', re.IGNORECASE)
_REF_ID_DOUBLE = re.compile(r'\bid\s*=\s*"([^"]*)"', re.IGNORECASE)
_REF_ID_SINGLE = re.compile(r"\bid\s*=\s*'([^']*)'", re.IGNORECASE)
_JSON_CITATION_TAG = re.compile(r'\A<(?:ref|kb|web)\s+[a-z_]+\s*=\s*\\"', re.IGNORECASE)


def canonical_source_handle(value: str) -> str:
    """Return a canonical current/legacy source handle, or an empty string."""
    value = value.strip()
    match = _SOURCE_HANDLE.fullmatch(value)
    if match:
        return value.lower()
    match = _LEGACY_SOURCE_HANDLE.fullmatch(value)
    if match:
        prefix = {"c": "chunk://", "d": "doc://", "b": "kb://", "w": "url://"}[
            match.group(1).lower()
        ]
        return prefix + match.group(2)
    return ""


def _parse_durable_uri(value: str) -> tuple[str, str] | None:
    match = _DURABLE_URI.fullmatch(value.strip())
    if match is None:
        return None
    return match.group(1).lower(), match.group(2)


def _rewrite_json_string_values(raw: str, rewrite: Callable[[str, str], str]) -> str:
    if not raw.strip():
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return raw

    def visit(key: str, item: object) -> object:
        if isinstance(item, str):
            return rewrite(key.lower(), item)
        if isinstance(item, list):
            return [visit(key, child) for child in item]
        if isinstance(item, dict):
            return {child_key: visit(child_key, child) for child_key, child in item.items()}
        return item

    try:
        rewritten = visit("", value)
        encoded = json.dumps(rewritten, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return raw
    return encoded.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")


def _merge_chunk_reference(dst: ChunkReference, src: ChunkReference) -> ChunkReference:
    return ChunkReference(
        chunk_id=dst.chunk_id,
        knowledge_id=dst.knowledge_id or src.knowledge_id,
        knowledge_base_id=dst.knowledge_base_id or src.knowledge_base_id,
        document_title=dst.document_title or src.document_title,
        chunk_index=dst.chunk_index or src.chunk_index,
        chunk_type=dst.chunk_type or src.chunk_type,
    )


@dataclass(frozen=True)
class ResolvedSource:
    prefix: str
    durable_id: str
    chunk: ChunkReference | None = None


class SourceRegistry:
    """Request-scoped source handles; registration alone does not grant citations."""

    def __init__(self, citations_enabled: bool = True) -> None:
        self.citations_enabled = citations_enabled
        self.chunks: BidirectionalHandleTable[ChunkReference] = BidirectionalHandleTable(
            "chunk://", 0, 1
        )
        self.documents: BidirectionalHandleTable[None] = BidirectionalHandleTable(
            "doc://", 0, 1
        )
        self.knowledge_bases: BidirectionalHandleTable[None] = BidirectionalHandleTable(
            "kb://", 0, 1
        )
        self.web_pages: BidirectionalHandleTable[str] = BidirectionalHandleTable(
            "url://", 0, 1
        )
        self._citable: set[str] = set()
        self._evidence_lock = RLock()

    def count(self) -> int:
        return self.chunks.size() + self.web_pages.size()

    def protocol_prompt(self) -> str:
        """Return the system-owned source and citation protocol for this request."""
        citation_rules = (
            _CITATION_ENABLED_PROTOCOL_PROMPT
            if self.citations_enabled
            else _CITATION_DISABLED_PROTOCOL_PROMPT
        )
        return _SOURCE_HANDLE_PROTOCOL_PROMPT + citation_rules

    def register_chunk(self, reference: ChunkReference, *, evidence: bool = True) -> str:
        reference = ChunkReference(
            chunk_id=reference.chunk_id.strip(),
            knowledge_id=reference.knowledge_id,
            knowledge_base_id=reference.knowledge_base_id,
            document_title=reference.document_title,
            chunk_index=reference.chunk_index,
            chunk_type=reference.chunk_type,
        )
        if not reference.chunk_id:
            return ""
        if is_source_handle_shaped(reference.chunk_id):
            return self._known_handle(self.chunks, reference.chunk_id)
        handle = self.chunks.register(
            reference.chunk_id,
            reference.chunk_id,
            reference,
            _merge_chunk_reference,
        )
        if evidence:
            self._mark_citable(handle)
        return handle

    def register_context_chunk(self, reference: ChunkReference) -> str:
        return self.register_chunk(reference, evidence=False)

    def register_document(self, durable_id: str) -> str:
        return self._register_plain_id(self.documents, durable_id)

    def register_knowledge_base(self, durable_id: str) -> str:
        return self._register_plain_id(self.knowledge_bases, durable_id)

    def register_web(self, raw_url: str, title: str = "", *, evidence: bool = True) -> str:
        raw_url = raw_url.strip()
        if not raw_url:
            return ""
        if is_source_handle_shaped(raw_url):
            return self._known_handle(self.web_pages, raw_url)
        key = _canonical_web_url(raw_url)
        handle = self.web_pages.register(
            key,
            raw_url,
            title,
            lambda previous, current: previous or current,
        )
        if evidence:
            self._mark_citable(handle)
        return handle

    def chunk_handle(self, durable_id: str) -> tuple[str, bool]:
        return self.chunks.handle_for_key(durable_id)

    def is_citable(self, handle: str) -> bool:
        canonical = canonical_source_handle(handle)
        with self._evidence_lock:
            return canonical in self._citable

    def resolve(self, handle: str) -> ResolvedSource | None:
        canonical = canonical_source_handle(handle)
        if not canonical:
            return None
        if canonical.startswith("chunk://"):
            durable_id, reference, found = self.chunks.resolve(canonical)
            return ResolvedSource("chunk://", durable_id, reference) if found else None
        if canonical.startswith("doc://"):
            durable_id, _metadata, found = self.documents.resolve(canonical)
            return ResolvedSource("doc://", durable_id) if found else None
        if canonical.startswith("kb://"):
            durable_id, _metadata, found = self.knowledge_bases.resolve(canonical)
            return ResolvedSource("kb://", durable_id) if found else None
        durable_id, _metadata, found = self.web_pages.resolve(canonical)
        return ResolvedSource("url://", durable_id) if found else None

    def decode_durable_text(self, text: str) -> str:
        """Restore known handles in prose to URLs or durable workspace URIs."""
        return self._rewrite_handles(
            text, lambda token, handle: self._durable_text(handle) or token
        )

    def decode_bare_text(self, text: str) -> str:
        """Restore known handles to raw IDs in expressions such as SQL."""
        return self._rewrite_handles(
            text, lambda token, handle: self._durable_id(handle) or token
        )

    def unresolved_text_handles(self, text: str) -> list[str]:
        """Return every handle-shaped token that lacks a current registry row."""
        unresolved: list[str] = []

        def collect(token: str, handle: str) -> str:
            if self._durable_id(handle) == "":
                unresolved.append(handle)
            return token

        self._rewrite_handles(text, collect)
        return unresolved

    def encode_durable_uris(self, text: str) -> str:
        """Turn durable ``weknora://`` references into this request's handles."""
        if not text or "weknora://" not in text.lower():
            return text

        def encode(match: re.Match[str]) -> str:
            kind, durable_id = match.group(1).lower(), match.group(2)
            return self._register_durable(kind, durable_id) or match.group(0)

        return _DURABLE_URI_TOKEN.sub(encode, text)

    def compact_known_text(self, text: str) -> str:
        """Compact only IDs already known to this request, after URI handling."""
        if not text:
            return text
        text = self.encode_durable_uris(text)
        pairs = (
            self.chunks.pairs()
            + self.documents.pairs()
            + self.knowledge_bases.pairs()
            + self.web_pages.pairs()
        )
        pairs.sort(key=lambda pair: len(pair.value), reverse=True)
        for pair in pairs:
            if pair.value:
                text = text.replace(pair.value, pair.handle)
        return text

    def encode_tool_calls_with_policy(
        self,
        tool_calls: Sequence[LLMToolCall],
        argument_allowed: Callable[[str, str], bool] | None,
    ) -> None:
        """Compact registered source IDs in explicitly permitted JSON fields."""
        for call in tool_calls:
            tool_name = call.function.name

            def encode(key: str, value: str) -> str:
                lower_key = key.lower()
                allowed = argument_allowed is None or argument_allowed(tool_name, lower_key)
                if allowed:
                    handle, found = self.handle_for_durable(value)
                    if found:
                        return handle
                return self.encode_durable_uris(value)

            call.function.arguments = _rewrite_json_string_values(
                call.function.arguments, encode
            )

    def register_tool_arguments(
        self,
        raw_arguments: str,
        allowed: Callable[[str], bool] | None,
        *,
        evidence: bool = False,
    ) -> None:
        """Register durable IDs only from structured, explicitly allowed fields."""
        if not raw_arguments.strip():
            return
        try:
            value = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            return

        def walk(key: str, item: object) -> None:
            if isinstance(item, str):
                lower_key = key.lower()
                if allowed is None or allowed(lower_key):
                    self._register_source_id_by_key(lower_key, item, evidence=evidence)
            elif isinstance(item, list):
                for child in item:
                    walk(key, child)
            elif isinstance(item, dict):
                for child_key, child in item.items():
                    walk(child_key, child)

        walk("", value)

    def decode_tool_calls_with_policy(
        self,
        tool_calls: Sequence[LLMToolCall],
        argument_allowed: Callable[[str, str], bool] | None,
        bare_text_allowed: Callable[[str, str], bool] | None = None,
    ) -> None:
        """Restore durable IDs in tool JSON, respecting per-tool key semantics."""
        for call in tool_calls:
            tool_name = call.function.name

            def decode(key: str, value: str) -> str:
                lower_key = key.lower()
                id_field = (
                    lower_key in SOURCE_KEY_SPACES
                    and (argument_allowed is None or argument_allowed(tool_name, lower_key))
                )
                if id_field:
                    identifier = value.strip()
                    handle = canonical_source_handle(identifier)
                    if handle:
                        return self._durable_id(handle) or value
                    durable = _parse_durable_uri(identifier)
                    if durable is not None:
                        return durable[1]
                if bare_text_allowed is not None and bare_text_allowed(tool_name, lower_key):
                    return self.decode_bare_text(value)
                return self.decode_durable_text(value)

            call.function.arguments = _rewrite_json_string_values(
                call.function.arguments, decode
            )

    def unresolved_tool_handles_with_policy(
        self,
        tool_name: str,
        raw_arguments: str,
        argument_allowed: Callable[[str, str], bool] | None,
    ) -> list[str]:
        """Find unresolved scheme handles and legacy ID handles in tool JSON."""
        if not raw_arguments.strip():
            return []
        try:
            value = json.loads(raw_arguments)
        except (json.JSONDecodeError, TypeError):
            return []
        unresolved: set[str] = set()

        def collect(key: str, item: object) -> None:
            if isinstance(item, str):
                unresolved.update(self.unresolved_text_handles(item))
                lower_key = key.lower()
                if lower_key not in SOURCE_KEY_SPACES or (
                    argument_allowed is not None
                    and not argument_allowed(tool_name, lower_key)
                ):
                    return
                handle = canonical_source_handle(item.strip())
                if handle and not self._durable_id(handle):
                    unresolved.add(handle)
            elif isinstance(item, list):
                for child in item:
                    collect(key, child)
            elif isinstance(item, dict):
                for child_key, child in item.items():
                    collect(child_key, child)

        collect("", value)
        return sorted(unresolved)

    def _register_source_id_by_key(self, key: str, value: str, *, evidence: bool) -> None:
        value = value.strip()
        durable = _parse_durable_uri(value)
        if durable is not None:
            value = durable[1]
        if not value or is_source_handle_shaped(value):
            return
        space = SOURCE_KEY_SPACES.get(key.lower())
        if space == "chunk":
            self.register_chunk(ChunkReference(chunk_id=value), evidence=evidence)
        elif space == "document":
            self.register_document(value)
        elif space == "document_ref":
            self.register_document(value.split("|", maxsplit=1)[0].strip())
        elif space == "knowledge_base":
            self.register_knowledge_base(value)
        elif space == "web":
            parsed = urlsplit(value)
            if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
                self.register_web(value, evidence=evidence)

    def expand_handle_text(self, text: str) -> str:
        """Expand model handles for user text, dropping unbacked handles."""
        def expand(_token: str, handle: str) -> str:
            resolved = self.resolve(handle)
            if resolved is None:
                return ""
            if resolved.prefix == "chunk://":
                citation = self.citation_tag(handle)
                if citation:
                    return citation
                if resolved.chunk and resolved.chunk.knowledge_id:
                    return f"weknora://doc/{resolved.chunk.knowledge_id}"
                return ""
            return self._durable_text(handle)

        return self._rewrite_handles(text, expand)

    def citation_tag(self, handle: str) -> str:
        """Render registered evidence citations when citation policy allows."""
        canonical = canonical_source_handle(handle)
        if not self.citations_enabled or not canonical or not self.is_citable(canonical):
            return ""
        resolved = self.resolve(canonical)
        if resolved is None:
            return ""
        if resolved.prefix == "url://":
            _key, title, found = self.web_pages.resolve(canonical)
            if not found:
                return ""
            return (
                f'<web url="{_escape_attribute(resolved.durable_id)}" '
                f'title="{_escape_attribute(title or "")}" />'
            )
        if resolved.prefix != "chunk://" or resolved.chunk is None:
            return ""
        attributes = (
            f'doc="{_escape_attribute(resolved.chunk.document_title)}" '
            f'chunk_id="{_escape_attribute(resolved.durable_id)}"'
        )
        if resolved.chunk.knowledge_base_id:
            attributes += f' kb_id="{_escape_attribute(resolved.chunk.knowledge_base_id)}"'
        return f"<kb {attributes} />"

    def expand_text(self, text: str) -> str:
        """Replace private citation tags and discard model-authored public tags."""
        if not text:
            return text
        text = _PUBLIC_KB_TAG.sub("", text)
        text = _PUBLIC_WEB_TAG.sub("", text)
        return _REF_CANDIDATE.sub(lambda match: self._rewrite_ref_tag(match.group(0)), text)

    def compact_public_citations(self, text: str, *, evidence: bool = False) -> str:
        """Replace canonical public citation tags with request-local private refs."""
        if not text:
            return text

        def rewrite_tag(tag: str, rewrite: Callable[[str], str]) -> str:
            if _JSON_CITATION_TAG.match(tag):
                try:
                    decoded = json.loads('"' + tag + '"')
                except json.JSONDecodeError:
                    return ""
                rewritten = rewrite(decoded)
                return json.dumps(rewritten, ensure_ascii=False)[1:-1]
            return rewrite(tag)

        def compact_chunk(tag: str) -> str:
            chunk_id = _attribute(_CHUNK_ATTR, tag)
            if not chunk_id:
                return tag
            handle = self.register_chunk(
                ChunkReference(
                    chunk_id=chunk_id,
                    knowledge_base_id=_attribute(_KB_ATTR, tag),
                    document_title=_attribute(_DOC_ATTR, tag),
                ),
                evidence=evidence,
            )
            return f'<ref id="{handle}"/>' if handle else tag

        def compact_web(tag: str) -> str:
            raw_url = _attribute(_URL_ATTR, tag)
            if not raw_url:
                return tag
            handle = self.register_web(raw_url, _attribute(_TITLE_ATTR, tag), evidence=evidence)
            return f'<ref id="{handle}"/>' if handle else tag

        text = _PUBLIC_KB_TAG.sub(
            lambda match: rewrite_tag(match.group(0), compact_chunk), text
        )
        return _PUBLIC_WEB_TAG.sub(
            lambda match: rewrite_tag(match.group(0), compact_web), text
        )

    def encode_messages_with_policies(
        self,
        messages: Sequence[Message],
        argument_allowed: Callable[[str, str], bool] | None = None,
        result_allowed: Callable[[str], bool] | None = None,
    ) -> list[Message]:
        """Encode replayed chat history without mutating caller-owned messages."""
        if not messages:
            return messages if isinstance(messages, list) else []
        output = deepcopy(list(messages))

        # Register all historical tool-call identifiers before compacting tool
        # output so earlier messages can reuse metadata found later in history.
        for message in output:
            process_result = message.role == "tool" and (
                result_allowed is None or result_allowed(message.name)
            )
            reasoning_before = message.reasoning_content
            if message.role == "assistant" or process_result:
                message.content = self.compact_public_citations(
                    message.content, evidence=False
                )
                message.reasoning_content = self.compact_public_citations(
                    message.reasoning_content, evidence=False
                )
            message.content = self.encode_durable_uris(message.content)
            message.reasoning_content = self.encode_durable_uris(message.reasoning_content)
            if message.reasoning_content != reasoning_before:
                _drop_stale_reasoning_signature(message)

            for part in message.multi_content:
                if part.type != "text":
                    continue
                if message.role == "assistant" or process_result:
                    part.text = self.compact_public_citations(part.text, evidence=False)
                part.text = self.encode_durable_uris(part.text)

            for call in message.tool_calls:
                tool_name = call.function.name
                self.register_tool_arguments(
                    call.function.arguments,
                    lambda key, name=tool_name: argument_allowed is None
                    or argument_allowed(name, key),
                )

        # Decode any durable IDs in replayed tool arguments and then re-encode
        # only identities registered by this request.
        for message in output:
            process_result = message.role == "tool" and (
                result_allowed is None or result_allowed(message.name)
            )
            if process_result:
                self._register_legacy_tool_references(message.content, evidence=False)
                message.content = self.compact_known_text(message.content)
                if message.name in {"web_search", "web_fetch"}:
                    message.content = self._restore_web_page_urls(message.content)
            self.encode_tool_calls_with_policy(message.tool_calls, argument_allowed)
        return output

    def _register_legacy_tool_references(self, text: str, *, evidence: bool) -> None:
        if not text:
            return
        for expression in (_KNOWLEDGE_ID_ATTR, _KNOWLEDGE_ID_ELEMENT):
            for match in expression.finditer(text):
                self.register_document(match.group(1).strip())
        for expression in (_KNOWLEDGE_BASE_ATTR, _KNOWLEDGE_BASE_ELEMENT):
            for match in expression.finditer(text):
                self.register_knowledge_base(match.group(1).strip())
        for match in _LEGACY_CHUNK_TAG.finditer(text):
            tag = match.group(0)
            chunk_id = _attribute(_CHUNK_ATTR, tag) or _attribute(_FAQ_ID_ATTR, tag)
            if not chunk_id:
                continue
            self.register_chunk(
                ChunkReference(
                    chunk_id=chunk_id,
                    knowledge_id=_attribute(_KNOWLEDGE_ID_ATTR, tag),
                    knowledge_base_id=_attribute(_KNOWLEDGE_BASE_ATTR, tag)
                    or _attribute(_KB_ATTR, tag),
                    document_title=_attribute(_KNOWLEDGE_TITLE_ATTR, tag)
                    or _attribute(_DOC_ATTR, tag),
                ),
                evidence=evidence,
            )

    def _restore_web_page_urls(self, text: str) -> str:
        def restore(match: re.Match[str]) -> str:
            handle = match.group(1)
            resolved = self.resolve(handle)
            header = _WEB_PAGE_URL_ATTR.sub("", match.group(0))
            if resolved is None or resolved.prefix != "url://":
                return header
            return header[:-1].rstrip() + f' url="{_escape_attribute(resolved.durable_id)}">'

        return _WEB_PAGE_HEADER.sub(restore, text)

    def handle_for_durable(self, durable_id: str) -> tuple[str, bool]:
        for table, key in (
            (self.chunks, durable_id),
            (self.documents, durable_id),
            (self.knowledge_bases, durable_id),
            (self.web_pages, _canonical_web_url(durable_id)),
        ):
            handle, found = table.handle_for_key(key)
            if found:
                return handle, True
        return "", False

    def _register_plain_id(self, table: BidirectionalHandleTable[None], durable_id: str) -> str:
        durable_id = durable_id.strip()
        if not durable_id:
            return ""
        if is_source_handle_shaped(durable_id):
            return self._known_handle(table, durable_id)
        return table.register(durable_id, durable_id, None)

    @staticmethod
    def _known_handle(table: BidirectionalHandleTable[Metadata], value: str) -> str:
        canonical = canonical_source_handle(value)
        return canonical if canonical and table.has(canonical) else ""

    def _mark_citable(self, handle: str) -> None:
        with self._evidence_lock:
            self._citable.add(handle)

    def _rewrite_handles(self, text: str, rewrite: Callable[[str, str], str]) -> str:
        if not text or "://" not in text:
            return text

        def replace_token(match: re.Match[str]) -> str:
            token = match.group(0)
            handle = canonical_source_handle(token)
            return rewrite(token, handle) if handle else token

        return _SOURCE_HANDLE_TOKEN.sub(replace_token, text)

    def _durable_id(self, handle: str) -> str:
        resolved = self.resolve(handle)
        return resolved.durable_id if resolved else ""

    def _durable_text(self, handle: str) -> str:
        resolved = self.resolve(handle)
        if resolved is None:
            return ""
        if resolved.prefix == "url://":
            return resolved.durable_id
        kind = resolved.prefix[:-3]
        return f"weknora://{kind}/{resolved.durable_id}"

    def _register_durable(self, kind: str, durable_id: str) -> str:
        if kind == "kb":
            return self.register_knowledge_base(durable_id)
        if kind == "doc":
            return self.register_document(durable_id)
        if kind == "chunk":
            return self.register_chunk(ChunkReference(chunk_id=durable_id), evidence=False)
        return ""

    def _rewrite_ref_tag(self, tag: str) -> str:
        if _JSON_CITATION_TAG.match(tag):
            try:
                decoded = json.loads('"' + tag + '"')
            except json.JSONDecodeError:
                return ""
            rewritten = self._rewrite_ref_tag(decoded)
            return json.dumps(rewritten, ensure_ascii=False)[1:-1]
        if _keep_literal_ref(tag) or not self.citations_enabled:
            return tag if _keep_literal_ref(tag) else ""
        match = _REF_TAG.search(tag)
        if not match:
            return ""
        return self.citation_tag(match.group(1))


def is_source_handle_shaped(value: str) -> bool:
    return bool(canonical_source_handle(value))


def _canonical_web_url(raw_url: str) -> str:
    try:
        parsed = urlsplit(raw_url.strip())
        if not parsed.scheme or not parsed.netloc:
            return raw_url.strip()
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parsed.query, ""))
    except ValueError:
        return raw_url.strip()


def _escape_attribute(value: str) -> str:
    # Match Go html.EscapeString's quote and apostrophe spellings.
    return html_escape(value, quote=True).replace("&quot;", "&#34;").replace("&#x27;", "&#39;")


def _attribute(expression: re.Pattern[str], tag: str) -> str:
    match = expression.search(tag)
    return html_unescape(match.group(1)) if match is not None else ""


def _drop_stale_reasoning_signature(message: Message) -> None:
    prefix = "anthropic-messages:"
    if message.reasoning_signature.startswith(prefix) and message.reasoning_signature.removeprefix(
        prefix
    ):
        message.reasoning_signature = ""


def _keep_literal_ref(tag: str) -> bool:
    if not tag.lower().startswith("<ref"):
        return False
    if "://" in tag:
        return False
    match = _REF_ID_DOUBLE.search(tag) or _REF_ID_SINGLE.search(tag)
    if match is None:
        return True
    source_id = html_unescape(match.group(1))
    return bool(source_id and not canonical_source_handle(source_id))


class _StreamHold:
    def __init__(self, hold_length: Callable[[str], int], transform: Callable[[str], str]) -> None:
        self._hold_length = hold_length
        self._transform = transform
        self._pending = ""

    def feed(self, chunk: str) -> str:
        combined = self._pending + chunk
        self._pending = ""
        hold = self._hold_length(combined)
        if 0 < hold <= len(combined):
            self._pending = combined[-hold:]
            combined = combined[:-hold]
        return self._transform(combined)

    def flush(self, transform: Callable[[str], str] | None = None) -> str:
        pending, self._pending = self._pending, ""
        return (transform or self._transform)(pending)


class HandleStreamDecoder:
    """Decode registered public handles without leaking split tokens between chunks."""

    def __init__(self, table: HandleTable) -> None:
        self._table = table
        self._stream = _StreamHold(self._hold_length, table.decode_known_text)

    def feed(self, chunk: str) -> str:
        return self._stream.feed(chunk)

    def flush(self) -> str:
        return self._stream.flush()

    def _hold_length(self, combined: str) -> int:
        start = len(combined)
        while start > 0 and _is_handle_token_char(combined[start - 1]):
            start -= 1
        tail = combined[start:]
        prefix = self._table._table.prefix
        if _could_be_numeric_handle(tail, prefix):
            return len(tail)
        return 0


class CitationStreamExpander:
    """Keep split citation tags private and expand each completed tag once."""

    def __init__(self, registry: SourceRegistry) -> None:
        self._registry = registry
        self._pending = ""

    def feed(self, chunk: str) -> str:
        data = self._pending + chunk
        self._pending = ""
        output: list[str] = []
        while data:
            index = data.find("<")
            if index < 0:
                output.append(data)
                break
            output.append(data[:index])
            data = data[index:]
            lower = data.lower()
            if _is_source_tag_pending(lower) and ">" not in data:
                self._pending = data
                break
            if _is_named_tag_start(lower, "ref"):
                end = data.find(">")
                if end < 0:
                    self._pending = data
                    break
                tag, data = data[: end + 1], data[end + 1 :]
                output.append(self._registry._rewrite_ref_tag(tag))
                continue
            if _is_named_tag_start(lower, "kb") or _is_named_tag_start(lower, "web"):
                end = data.find(">")
                if end < 0:
                    self._pending = data
                    break
                data = data[end + 1 :]
                continue
            output.append("<")
            data = data[1:]
        return "".join(output)

    def flush(self) -> str:
        pending, self._pending = self._pending, ""
        if _is_source_tag_pending(pending.lower()) and not _keep_literal_ref(pending):
            return ""
        return self._registry._rewrite_ref_tag(pending)


class SourceTextStreamDecoder:
    """Compose citation and source-handle stream stages in Go-compatible order."""

    def __init__(self, registry: SourceRegistry) -> None:
        self._citations = CitationStreamExpander(registry)
        self._handles = _StreamHold(
            _source_handle_hold_length,
            registry.expand_handle_text,
        )

    def feed(self, chunk: str) -> str:
        return self._handles.feed(self._citations.feed(chunk))

    def flush(self) -> str:
        tail = self._citations.flush()
        return self._handles.feed(tail) + self._handles.flush()


def _is_named_tag_start(value: str, name: str) -> bool:
    prefix = "<" + name
    if not value.startswith(prefix):
        return False
    return len(value) == len(prefix) or value[len(prefix)] in " \t\r\n>"


def _is_source_tag_pending(value: str) -> bool:
    for name in ("ref", "kb", "web"):
        prefix = "<" + name
        if (len(value) <= len(prefix) and prefix.startswith(value)) or _is_named_tag_start(value, name):
            return True
    return False


def _source_handle_hold_length(combined: str) -> int:
    # Go strings.ToLower uses the Unicode simple mapping per rune. Python's
    # full lowercase expands U+0130 to two code points, changing token-boundary
    # decisions for handles that follow it in the same provider chunk.
    lower = "".join(
        "i" if character == "\u0130" else character.lower()
        for character in combined
    )
    hold = 0
    for prefix in _SOURCE_PREFIXES:
        index = lower.rfind(prefix)
        if index >= 0 and _at_token_boundary(lower, index):
            suffix = lower[index + len(prefix) :]
            if not suffix or all(char in "0123456789" for char in suffix):
                hold = max(hold, len(lower) - index)
        for size in range(1, len(prefix)):
            start = len(lower) - size
            if start >= 0 and lower.endswith(prefix[:size]) and _at_token_boundary(lower, start):
                hold = max(hold, size)
    return hold


def _at_token_boundary(text: str, index: int) -> bool:
    if index == 0:
        return True
    previous = text[index - 1]
    return not (
        "a" <= previous <= "z"
        or "A" <= previous <= "Z"
        or "0" <= previous <= "9"
        or previous == "_"
    )


def _is_handle_token_char(char: str) -> bool:
    return (
        "a" <= char <= "z"
        or "A" <= char <= "Z"
        or "0" <= char <= "9"
        or char in "-_"
    )


def _could_be_numeric_handle(value: str, prefix: str) -> bool:
    if not value or not prefix:
        return False
    if prefix.startswith(value):
        return True
    if not value.startswith(prefix) or len(value) == len(prefix):
        return False
    return all("0" <= char <= "9" for char in value[len(prefix) :])
