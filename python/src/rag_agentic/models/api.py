"""Protocol-neutral model request contracts and reasoning helpers.

These types port the protocol-neutral contracts from Tencent/WeKnora's
``internal/models/api/types.go`` and ``options.go`` (see the repository
LICENSE). Provider adapters own wire-specific mapping; ``to_wire`` preserves
the JSON names and omission rules of those Go contracts for callers that
serialize the neutral request directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import base64
import logging
import os
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping, NewType, TypeAlias


class API(str):
    """Protocol identifier; unknown values remain representable for validation."""

    OPENAI_COMPLETIONS: ClassVar[API]
    OPENAI_RESPONSES: ClassVar[API]
    ANTHROPIC_MESSAGES: ClassVar[API]
    GOOGLE_GENERATIVE_AI: ClassVar[API]
    OLLAMA: ClassVar[API]

    def known(self) -> bool:
        return self in KNOWN_APIS


API.OPENAI_COMPLETIONS = API("openai-completions")
API.OPENAI_RESPONSES = API("openai-responses")
API.ANTHROPIC_MESSAGES = API("anthropic-messages")
API.GOOGLE_GENERATIVE_AI = API("google-generative-ai")
API.OLLAMA = API("ollama")
KNOWN_APIS = frozenset(
    {
        API.OPENAI_COMPLETIONS,
        API.OPENAI_RESPONSES,
        API.ANTHROPIC_MESSAGES,
        API.GOOGLE_GENERATIVE_AI,
        API.OLLAMA,
    }
)

ReasoningEffort = NewType("ReasoningEffort", str)
MessageKind = NewType("MessageKind", str)
CacheRetention = NewType("CacheRetention", str)
MESSAGE_KIND_COMPACTION_SUMMARY = MessageKind("compaction_summary")
CACHE_RETENTION_NONE = CacheRetention("none")
CACHE_RETENTION_SHORT = CacheRetention("short")
CACHE_RETENTION_LONG = CacheRetention("long")

ProviderMetadata: TypeAlias = Mapping[str, Any]
ToolCallMetadata: TypeAlias = Mapping[str, Any]
StorageImageReader: TypeAlias = Callable[[str], bytes | None]


REASONING_OFF = "off"
REASONING_AUTO = "auto"
REASONING_MINIMAL = "minimal"
REASONING_LOW = "low"
REASONING_MEDIUM = "medium"
REASONING_HIGH = "high"
REASONING_XHIGH = "xhigh"
REASONING_MAX = "max"

REASONING_LADDER = [
    REASONING_MINIMAL,
    REASONING_LOW,
    REASONING_MEDIUM,
    REASONING_HIGH,
    REASONING_XHIGH,
    REASONING_MAX,
]
ALL_REASONING_EFFORTS = [REASONING_OFF, REASONING_AUTO, *REASONING_LADDER]

_REASONING_ALIASES = {
    "none": REASONING_OFF,
    "false": REASONING_OFF,
    "disabled": REASONING_OFF,
    "true": REASONING_AUTO,
    "enabled": REASONING_AUTO,
    "default": REASONING_AUTO,
    "on": REASONING_AUTO,
}


def parse_reasoning_effort(raw: str) -> tuple[str, bool]:
    """Return (canonical effort, accepted); empty means no preference."""
    if raw == "":
        return "", True
    if raw in ALL_REASONING_EFFORTS:
        return raw, True
    if raw in _REASONING_ALIASES:
        return _REASONING_ALIASES[raw], True
    return "", False


def sanitize_reasoning_effort(raw: str, source: str) -> str:
    """Validate a persisted/configured level, dropping unknown values."""
    level, accepted = parse_reasoning_effort(raw)
    if not accepted:
        logging.getLogger(__name__).warning(
            "[Reasoning] ignoring invalid reasoning_effort %r from %s (expected one of %s)",
            raw,
            source,
            ALL_REASONING_EFFORTS,
        )
        return ""
    return level


def _is_enabled(level: str) -> bool:
    return level != "" and level != REASONING_OFF


def reasoning_effort_enabled(level: str) -> bool:
    return _is_enabled(level)


def reasoning_effort_graded(level: str) -> bool:
    return level in REASONING_LADDER


@dataclass
class ThinkingLevelMap:
    """Map neutral levels to provider values, preserving missing/null semantics."""

    values: Mapping[str, str | None] = field(default_factory=dict)

    def supports(self, level: str) -> bool:
        if level in self.values:
            return self.values[level] is not None
        if level in (REASONING_XHIGH, REASONING_MAX):
            return False
        return True

    def value(self, level: str) -> str:
        if level in self.values and self.values[level] is not None:
            return self.values[level]  # type: ignore[return-value]
        return level

    def clamp(self, level: str) -> str:
        if level not in REASONING_LADDER or self.supports(level):
            return level
        index = REASONING_LADDER.index(level)
        for candidate in REASONING_LADDER[index + 1 :]:
            if self.supports(candidate):
                return candidate
        for candidate in reversed(REASONING_LADDER[:index]):
            if self.supports(candidate):
                return candidate
        return REASONING_AUTO

    def supported_levels(self) -> list[str]:
        return [level for level in ALL_REASONING_EFFORTS if self.supports(level)]


def tag_signature(protocol: API | str, signature: str) -> str:
    if signature == "":
        return ""
    return f"{protocol}:{signature}"


def signature_for(protocol: API | str, tagged: str) -> str:
    prefix = f"{protocol}:"
    return tagged[len(prefix) :] if tagged.startswith(prefix) else ""


@dataclass
class FunctionDef:
    name: str = ""
    description: str = ""
    parameters: Any = None

    def to_wire(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


@dataclass
class Tool:
    type: str = ""
    function: FunctionDef = field(default_factory=FunctionDef)

    def to_wire(self) -> dict[str, Any]:
        return {"type": self.type, "function": self.function.to_wire()}


@dataclass
class ImageURL:
    url: str = ""
    detail: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"url": self.url}
        if self.detail != "":
            wire["detail"] = self.detail
        return wire


@dataclass
class MessageContentPart:
    type: str = ""
    text: str = ""
    image_url: ImageURL | None = None

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"type": self.type}
        if self.text != "":
            wire["text"] = self.text
        if self.image_url is not None:
            wire["image_url"] = self.image_url.to_wire()
        return wire


@dataclass
class FunctionCall:
    name: str = ""
    arguments: str = ""

    def to_wire(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass
class ToolCall:
    id: str = ""
    type: str = ""
    function: FunctionCall = field(default_factory=FunctionCall)
    provider_metadata: ToolCallMetadata = field(default_factory=dict)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"id": self.id, "type": self.type, "function": self.function.to_wire()}
        if self.provider_metadata:
            wire["provider_metadata"] = dict(self.provider_metadata)
        return wire


@dataclass
class LLMToolCall:
    """Tool invocation emitted by a model, distinct from a tool definition."""

    id: str = ""
    type: str = ""
    function: FunctionCall = field(default_factory=FunctionCall)
    provider_metadata: ProviderMetadata = field(default_factory=dict)
    # Request-local decode audit state. Providers and persisted chat messages
    # must never receive these fields.
    model_arguments: str = ""
    argument_resolution: str = ""
    unresolved_handles: list[str] = field(default_factory=list)


@dataclass
class TokenUsage:
    """Provider token counts with explicit prompt-cache accounting state."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cache_miss_tokens: int = 0
    cache_reported: bool = False
    cache_status: str = ""
    context_token_scale: float = 0.0

    def set_prompt_cache_usage(self, read: int, write: int, miss: int, reported: bool) -> None:
        read, write, miss = max(0, read), max(0, write), max(0, miss)
        self.cached_tokens = self.cache_read_tokens = read
        self.cache_write_tokens = write
        self.cache_miss_tokens = miss
        self.cache_reported = reported
        self.cache_status = "unreported" if not reported else "hit" if read > 0 else "miss"

    def mark_prompt_cache_unsupported(self) -> None:
        self.set_prompt_cache_usage(0, 0, 0, False)
        self.cache_status = "unsupported"

    def accumulate(self, other: TokenUsage) -> None:
        """Add one call's usage while keeping cache counts as prompt subsets."""
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.cached_tokens += other.cached_tokens
        self.cache_read_tokens += other.cache_read_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.cache_miss_tokens += other.cache_miss_tokens
        self.cache_reported = self.cache_reported or other.cache_reported

        # Scale is a ratio, not a count; keep the newest actual measurement.
        if other.context_token_scale > 0:
            self.context_token_scale = other.context_token_scale

        if not self.cache_reported:
            if not self.cache_status:
                self.cache_status = other.cache_status or "unreported"
            elif not (
                self.cache_status == "unsupported" and other.cache_status == "unsupported"
            ):
                self.cache_status = "unreported"
        elif self.cache_read_tokens > 0:
            self.cache_status = "hit"
        else:
            self.cache_status = "miss"

    def prompt_cache_hit_rate(self) -> float:
        """Return cache-read tokens as a percentage of provider prompt tokens."""
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cache_read_tokens / self.prompt_tokens * 100.0


@dataclass
class ChatResponse:
    """Neutral model response returned by protocol adapters."""

    content: str = ""
    reasoning_content: str = ""
    reasoning_signature: str = ""
    reasoning_metadata: ProviderMetadata = field(default_factory=dict)
    tool_calls: list[LLMToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    # Runtime-only identity for streamed answer events; never sent to a provider.
    answer_event_id: str = ""
    # Runtime-only signal: a provider stream ended because its caller cancelled
    # the turn. This is intentionally excluded from wire/API serialization.
    cancelled: bool = False
    # Runtime-only route identity for provider-issued state from a backup.
    replay_model_key: str = field(default="", repr=False, compare=False)


@dataclass
class Message:
    role: str = ""
    content: str = ""
    multi_content: list[MessageContentPart] = field(default_factory=list)
    name: str = ""
    tool_call_id: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    reasoning_content: str = ""
    reasoning_signature: str = ""
    reasoning_metadata: ProviderMetadata = field(default_factory=dict)
    kind: MessageKind = MessageKind("")
    turn_id: str = ""
    # Runtime-only issuer identity; never included in a provider request body.
    replay_model_key: str = field(default="", repr=False, compare=False)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.multi_content:
            wire["multi_content"] = [part.to_wire() for part in self.multi_content]
        if self.name != "":
            wire["name"] = self.name
        if self.tool_call_id != "":
            wire["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            wire["tool_calls"] = [call.to_wire() for call in self.tool_calls]
        if self.images:
            wire["images"] = list(self.images)
        if self.reasoning_content != "":
            wire["reasoning_content"] = self.reasoning_content
        if self.reasoning_signature != "":
            wire["reasoning_signature"] = self.reasoning_signature
        if self.reasoning_metadata:
            wire["reasoning_metadata"] = dict(self.reasoning_metadata)
        # kind and turn_id are internal engine bookkeeping, as in Go's json:"-".
        return wire


@dataclass
class Options:
    runtime_notice: str = ""
    temperature: float = 0.0
    top_p: float = 0.0
    seed: int = 0
    max_tokens: int = 0
    max_completion_tokens: int = 0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    thinking: bool | None = None
    reasoning_effort: str = ""
    thinking_budget_tokens: int = 0
    tools: list[Tool] = field(default_factory=list)
    tool_choice: str = ""
    parallel_tool_calls: bool | None = None
    format: Any = None
    prompt_cache_key: str = ""
    cache_retention: CacheRetention = CacheRetention("")
    isolated: bool = False
    # Keep required-image requests from silently degrading into text calls.
    require_image_input: bool = False

    def completion_budget(self) -> int:
        if self.max_completion_tokens > 0:
            return self.max_completion_tokens
        return self.max_tokens

    def reasoning(self) -> tuple[str, bool]:
        level, accepted = parse_reasoning_effort(self.reasoning_effort)
        if accepted and level != "":
            return level, True
        if self.thinking is not None:
            return (REASONING_AUTO if self.thinking else REASONING_OFF), True
        return "", False

    def thinking_requested(self) -> bool:
        level, requested = self.reasoning()
        return requested and _is_enabled(level)

    def to_wire(self) -> dict[str, Any]:
        # These fields have no omitempty tag in Go, so their zero values remain.
        wire: dict[str, Any] = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
            "thinking": self.thinking,
        }
        if self.reasoning_effort != "":
            wire["reasoning_effort"] = self.reasoning_effort
        if self.thinking_budget_tokens != 0:
            wire["thinking_budget_tokens"] = self.thinking_budget_tokens
        if self.tools:
            wire["tools"] = [tool.to_wire() for tool in self.tools]
        if self.tool_choice != "":
            wire["tool_choice"] = self.tool_choice
        if self.parallel_tool_calls is not None:
            wire["parallel_tool_calls"] = self.parallel_tool_calls
        if self.format is not None:
            wire["format"] = self.format
        # Runtime notice, prompt cache, isolation, and required-image flags are
        # internal Go json:"-" fields and must never leak into this representation.
        return wire


ISOLATED_EXTRA_BODY_KEYS = frozenset(
    {
        "tools", "tool_choice", "parallel_tool_calls", "functions", "function_call",
        "previous_response_id", "conversation", "store", "include", "plugins",
        "web_search_options", "temperature",
    }
)


def merge_extra_body(body: dict[str, Any], extra: Mapping[str, Any], isolated: bool) -> None:
    """Copy provider extras without replacing explicit request fields."""
    for key, value in extra.items():
        if key in body or (isolated and key in ISOLATED_EXTRA_BODY_KEYS):
            continue
        body[key] = value


def clamp_prompt_cache_key(key: str) -> str:
    """Limit a cache routing key to the provider's 64 Unicode characters."""
    return "" if key == "" else key[:64]


def resolve_cache_retention(options: Options | None) -> str:
    """Return the requested cache retention, defaulting to short."""
    if options is not None and options.cache_retention != "":
        return options.cache_retention
    return str(CACHE_RETENTION_SHORT)


def cache_control_for(retention: str, long_ttl: str = "") -> dict[str, str] | None:
    """Build a cache-control marker or return None when caching is disabled."""
    if retention == CACHE_RETENTION_NONE:
        return None
    marker = {"type": "ephemeral"}
    if retention == CACHE_RETENTION_LONG and long_ttl != "":
        marker["ttl"] = long_ttl
    return marker


def apply_cache_control_breakpoints(payload: dict[str, Any], marker: Mapping[str, str] | None) -> None:
    """Mark the first instruction, last tool and last eligible conversation content."""
    if marker is None:
        return
    messages = payload.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") in ("system", "developer"):
                _add_cache_control_to_message_content(message, marker)
                break
    tools = payload.get("tools")
    if isinstance(tools, list) and tools and isinstance(tools[-1], dict):
        tools[-1]["cache_control"] = dict(marker)
    if isinstance(messages, list):
        for message in reversed(messages):
            if isinstance(message, dict) and message.get("role") in ("user", "assistant", "tool"):
                if _add_cache_control_to_message_content(message, marker):
                    break


def _add_cache_control_to_message_content(message: dict[str, Any], marker: Mapping[str, str]) -> bool:
    if "content" not in message or message["content"] is None:
        return False
    content = message["content"]
    if isinstance(content, str):
        if content == "":
            return False
        message["content"] = [{"type": "text", "text": content, "cache_control": dict(marker)}]
        return True
    if isinstance(content, list):
        for part in reversed(content):
            if isinstance(part, dict) and part.get("type") in ("text", "tool_result"):
                part["cache_control"] = dict(marker)
                return True
    return False


_SPECIAL_TOKEN_REPLACEMENTS = (
    ("<|", "<\u200b|"),
    ("<｜", "<\u200b｜"),
    ("<start_of_turn>", "<\u200bstart_of_turn>"),
    ("<end_of_turn>", "<\u200bend_of_turn>"),
    ("[INST]", "[\u200bINST]"),
    ("[/INST]", "[/\u200bINST]"),
    ("<<SYS>>", "<\u200b<SYS>>"),
    ("<</SYS>>", "<\u200b</SYS>>"),
)


def _neutralize_special_token_literals(text: str) -> str:
    for literal, replacement in _SPECIAL_TOKEN_REPLACEMENTS:
        text = text.replace(literal, replacement)
    return text


def neutralize_message_special_tokens(message: Message) -> Message:
    """Copy a message and break chat-template delimiters in text payloads.

    The caller's history stays untouched; structured roles and non-text
    multimodal parts are retained as-is.
    """
    multi_content = message.multi_content
    if multi_content:
        multi_content = [
            replace(part, text=_neutralize_special_token_literals(part.text))
            if part.type == "text"
            else replace(part)
            for part in multi_content
        ]

    tool_calls = message.tool_calls
    if tool_calls:
        tool_calls = [
            replace(
                call,
                function=replace(
                    call.function,
                    arguments=_neutralize_special_token_literals(call.function.arguments),
                ),
            )
            for call in tool_calls
        ]

    return replace(
        message,
        content=_neutralize_special_token_literals(message.content),
        reasoning_content=_neutralize_special_token_literals(message.reasoning_content),
        multi_content=multi_content,
        tool_calls=tool_calls,
    )


_IMAGE_PROVIDER_SCHEMES = ("local", "minio", "cos", "tos", "s3", "oss", "ks3", "obs", "dummy")


def _provider_scheme(storage_url: str) -> str:
    candidate = storage_url
    if candidate.startswith("storage://"):
        wrapped = candidate[len("storage://") :]
        backend_id, separator, provider_url = wrapped.partition("/")
        if not separator or not backend_id.strip() or not provider_url:
            return ""
        candidate = provider_url
    for provider in _IMAGE_PROVIDER_SCHEMES:
        if candidate.startswith(f"{provider}://"):
            return provider
    return ""


def _read_local_image_bytes(storage_url: str) -> bytes | None:
    relative_path = storage_url.removeprefix("local://")
    base_dir = os.environ.get("LOCAL_STORAGE_BASE_DIR", "")
    if base_dir == "":
        base_dir = "/data/files"
    parts = relative_path.replace("/", os.sep).split(os.sep)
    path = Path(base_dir).joinpath(*parts)
    try:
        return path.read_bytes()
    except OSError:
        logging.getLogger(__name__).warning("[image-resolve] failed to read local file %s", path)
        return None


def _detect_image_content_type(data: bytes) -> str:
    """Detect common image formats from bytes, matching Go's HTTP sniffing."""
    sample = data[:512]
    first_non_whitespace = len(sample) - len(sample.lstrip(b"\t\n\x0c\r "))
    text_sample = sample[first_non_whitespace:]

    for signature in (
        b"<!DOCTYPE HTML",
        b"<HTML",
        b"<HEAD",
        b"<SCRIPT",
        b"<IFRAME",
        b"<H1",
        b"<DIV",
        b"<FONT",
        b"<TABLE",
        b"<A",
        b"<STYLE",
        b"<TITLE",
        b"<B",
        b"<BODY",
        b"<BR",
        b"<P",
        b"<!--",
    ):
        candidate = text_sample[: len(signature)].upper()
        if candidate == signature and len(text_sample) > len(signature) and text_sample[len(signature)] in (0x20, 0x3E):
            return "text/html; charset=utf-8"
    if text_sample[:5] == b"<?xml":
        return "text/xml; charset=utf-8"
    if sample.startswith(b"%PDF-"):
        return "application/pdf"
    if sample.startswith(b"%!PS-Adobe-"):
        return "application/postscript"
    if len(sample) >= 4 and sample.startswith(b"\xfe\xff"):
        return "text/plain; charset=utf-16be"
    if len(sample) >= 4 and sample.startswith(b"\xff\xfe"):
        return "text/plain; charset=utf-16le"
    if len(sample) >= 4 and sample.startswith(b"\xef\xbb\xbf"):
        return "text/plain; charset=utf-8"

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 14 and data[:4] == b"RIFF" and data[8:14] == b"WEBPVP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    if data.startswith((b"\x00\x00\x01\x00", b"\x00\x00\x02\x00")):
        return "image/x-icon"

    if len(sample) >= 12 and sample[:4] == b"FORM" and sample[8:12] == b"AIFF":
        return "audio/aiff"
    if sample.startswith(b"ID3"):
        return "audio/mpeg"
    if sample.startswith(b"OggS\x00"):
        return "application/ogg"
    if sample.startswith(b"MThd\x00\x00\x00\x06"):
        return "audio/midi"
    if len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"AVI ":
        return "video/avi"
    if len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"WAVE":
        return "audio/wave"
    if _is_mp4(sample):
        return "video/mp4"
    if sample.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"

    if len(sample) >= 36 and sample[:34] == b"\x00" * 34 and sample[34:36] == b"LP":
        return "application/vnd.ms-fontobject"
    if sample.startswith(b"\x00\x01\x00\x00"):
        return "font/ttf"
    if sample.startswith(b"OTTO"):
        return "font/otf"
    if sample.startswith(b"ttcf"):
        return "font/collection"
    if sample.startswith(b"wOFF"):
        return "font/woff"
    if sample.startswith(b"wOF2"):
        return "font/woff2"

    if sample.startswith(b"\x1f\x8b\x08"):
        return "application/x-gzip"
    if sample.startswith(b"PK\x03\x04"):
        return "application/zip"
    if sample.startswith((b"Rar!\x1a\x07\x00", b"Rar!\x1a\x07\x01\x00")):
        return "application/x-rar-compressed"
    if sample.startswith(b"\x00asm"):
        return "application/wasm"

    if any(byte <= 0x08 or byte == 0x0B or 0x0E <= byte <= 0x1A or 0x1C <= byte <= 0x1F for byte in text_sample):
        return "application/octet-stream"
    return "text/plain; charset=utf-8"


def _is_mp4(data: bytes) -> bool:
    if len(data) < 12:
        return False
    box_size = int.from_bytes(data[:4], "big")
    if len(data) < box_size or box_size % 4 != 0 or data[4:8] != b"ftyp":
        return False
    for offset in range(8, box_size, 4):
        if offset == 12:
            continue
        if data[offset : offset + 3] == b"mp4":
            return True
    return False


def resolve_image_url_for_llm(
    image_url: str,
    storage_reader: StorageImageReader | None = None,
) -> str:
    """Convert stored image references to data URIs; pass direct URLs through.

    ``storage_reader`` is the application-owned tenant/storage boundary. It
    receives the original storage URL and returns bytes, or ``None`` to use
    the local-storage fallback.
    """
    if image_url.startswith(("data:", "http://", "https://")):
        return image_url
    if not (image_url.startswith("resource://") or _provider_scheme(image_url)):
        return image_url

    data = storage_reader(image_url) if storage_reader is not None else None
    if data is None:
        data = _read_local_image_bytes(image_url)
    if data is None:
        return image_url

    mime_type = _detect_image_content_type(data)
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
