"""Text embedding adapter for Ollama's native ``/api/embed`` API.

Ported from ``internal/models/embedding/ollama.go`` and its provider
configuration in ``internal/models/embedding/embedder.go`` (see LICENSE).
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
import math
import re
import struct
from threading import Event
from typing import Any, Mapping, Sequence

from rag_agentic.models.api import TokenUsage
from rag_agentic.models.protocols.ollama_service import OllamaService
from rag_agentic.models.usage_observer import observe_usage, run_metered_batch


_DURATION_PART = re.compile(r"(\d+(?:\.\d*)?|\.\d+)(ns|us|µs|μs|ms|s|m|h)")
_DURATION_NS = {
    "ns": Decimal(1),
    "us": Decimal(1_000),
    "µs": Decimal(1_000),
    "μs": Decimal(1_000),
    "ms": Decimal(1_000_000),
    "s": Decimal(1_000_000_000),
    "m": Decimal(60_000_000_000),
    "h": Decimal(3_600_000_000_000),
}
_MAX_DURATION_NS = (1 << 63) - 1
_KEEP_ALIVE_ERROR = (
    "invalid Ollama embedding keep_alive: use a non-negative duration "
    "(e.g. 30m), 0, or -1"
)


def _duration_ns(value: str) -> int:
    """Parse the duration syntax accepted by Go's ``time.ParseDuration``."""
    source = value.strip()
    if not source:
        raise ValueError(_KEEP_ALIVE_ERROR)
    sign = 1
    if source[0] in "+-":
        if source[0] == "-":
            sign = -1
        source = source[1:]
    if source == "0":
        return 0
    if not source:
        raise ValueError(_KEEP_ALIVE_ERROR)

    total = Decimal(0)
    position = 0
    while position < len(source):
        match = _DURATION_PART.match(source, position)
        if match is None:
            raise ValueError(_KEEP_ALIVE_ERROR)
        try:
            total += Decimal(match.group(1)) * _DURATION_NS[match.group(2)]
        except InvalidOperation as exc:
            raise ValueError(_KEEP_ALIVE_ERROR) from exc
        if total > _MAX_DURATION_NS:
            raise ValueError(_KEEP_ALIVE_ERROR)
        position = match.end()
    return sign * int(total)


def _fractional_component(value_ns: int, unit_ns: int, suffix: str) -> str:
    whole, remainder = divmod(value_ns, unit_ns)
    if remainder == 0:
        return f"{whole}{suffix}"
    digits = len(str(unit_ns)) - 1
    fraction = f"{remainder:0{digits}d}".rstrip("0")
    return f"{whole}.{fraction}{suffix}"


def _format_go_duration(value_ns: int) -> str | int:
    """Match Ollama's Duration JSON representation for non-negative values."""
    if value_ns < 0:
        return -1
    if value_ns == 0:
        return "0s"
    if value_ns >= 3_600_000_000_000:
        hours, remainder = divmod(value_ns, 3_600_000_000_000)
        minutes, remainder = divmod(remainder, 60_000_000_000)
        return (
            f"{hours}h{minutes}m{_fractional_component(remainder, 1_000_000_000, 's')}"
        )
    if value_ns >= 60_000_000_000:
        minutes, remainder = divmod(value_ns, 60_000_000_000)
        return f"{minutes}m{_fractional_component(remainder, 1_000_000_000, 's')}"
    if value_ns >= 1_000_000_000:
        return _fractional_component(value_ns, 1_000_000_000, "s")
    if value_ns >= 1_000_000:
        return _fractional_component(value_ns, 1_000_000, "ms")
    if value_ns >= 1_000:
        return _fractional_component(value_ns, 1_000, "µs")
    return f"{value_ns}ns"


def _parse_keep_alive(extra_config: Mapping[str, str] | None) -> str | int | None:
    value = (extra_config or {}).get("keep_alive", "").strip()
    if not value:
        return None
    if value == "-1":
        return -1
    duration = _duration_ns(value)
    if duration < 0:
        raise ValueError(_KEEP_ALIVE_ERROR)
    return _format_go_duration(duration)


def _as_float32(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Ollama embedding vector values must be numbers")
    if not math.isfinite(value):
        raise ValueError("Ollama embedding vector value must be finite")
    try:
        return struct.unpack("!f", struct.pack("!f", value))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError("Ollama embedding vector value exceeds float32 range") from exc


def _parse_embeddings(response: Any) -> list[list[float]]:
    if not isinstance(response, dict):
        raise ValueError("Ollama embeddings response must be an object")
    model = response.get("model")
    if model is not None and not isinstance(model, str):
        raise ValueError("Ollama embedding model must be a string")
    for field in ("total_duration", "load_duration", "prompt_eval_count"):
        value = response.get(field)
        if value is not None and (
            type(value) is not int or value < -(1 << 63) or value > (1 << 63) - 1
        ):
            raise ValueError(f"Ollama embedding {field} must be an integer")
    vectors = response.get("embeddings")
    if vectors is None:
        return []
    if not isinstance(vectors, list):
        raise ValueError("Ollama embeddings must be an array")
    output: list[list[float]] = []
    for vector in vectors:
        if vector is None:
            output.append([])
            continue
        if not isinstance(vector, list):
            raise ValueError("Ollama embedding vector must be an array")
        output.append([_as_float32(value) for value in vector])
    return output


class OllamaEmbedder:
    """Ollama text embedder with model lifecycle and Go-compatible defaults."""

    def __init__(
        self,
        *,
        service: OllamaService,
        model_name: str,
        truncate_prompt_tokens: int = 0,
        dimensions: int = 0,
        model_id: str = "",
        supports_dimension_override: bool = False,
        extra_config: Mapping[str, str] | None = None,
    ):
        self.service = service
        self.model_name = model_name or "nomic-embed-text"
        self.truncate_prompt_tokens = truncate_prompt_tokens
        self.dimensions = dimensions
        self.model_id = model_id
        self.supports_dimension_override = supports_dimension_override
        self.keep_alive = _parse_keep_alive(extra_config)

    def set_supports_dimension_override(self, supported: bool) -> None:
        self.supports_dimension_override = supported

    def build_embedding_request(self, texts: Sequence[str]) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.model_name,
            "input": list(texts),
            "options": {},
            # Ollama should truncate at the model context when no explicit
            # num_ctx override is configured. This is the same behavior as
            # Go's EmbedRequest with Truncate set to true.
            "truncate": True,
        }
        if self.keep_alive is not None:
            request["keep_alive"] = self.keep_alive
        if self.supports_dimension_override and self.dimensions > 0:
            request["dimensions"] = self.dimensions
        if self.truncate_prompt_tokens > 0:
            request["options"]["num_ctx"] = self.truncate_prompt_tokens
        return request

    def embed(self, text: str, *, timeout: float | None = None) -> list[float]:
        try:
            vectors = self.batch_embed([text], timeout=timeout)
        except Exception as exc:
            raise RuntimeError(f"failed to embed text: {exc}") from exc
        if not vectors:
            raise RuntimeError("failed to embed text: Ollama returned no vectors")
        return vectors[0]

    def batch_embed(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> list[list[float]]:
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("embedding batch canceled")
        if timeout is None and cancellation_event is None:
            self.service.ensure_model_available(self.model_name)
        elif timeout is None:
            self.service.ensure_model_available(
                self.model_name, cancellation_event=cancellation_event
            )
        elif cancellation_event is None:
            self.service.ensure_model_available(self.model_name, timeout=timeout)
        else:
            self.service.ensure_model_available(
                self.model_name,
                timeout=timeout,
                cancellation_event=cancellation_event,
            )
        if cancellation_event is not None and cancellation_event.is_set():
            raise RuntimeError("embedding batch canceled")
        request = self.build_embedding_request(texts)

        def send():
            if timeout is None:
                if cancellation_event is None:
                    answer = self.service.embeddings(request)
                else:
                    answer = self.service.embeddings(
                        request, cancellation_event=cancellation_event
                    )
            elif cancellation_event is None:
                answer = self.service.embeddings(request, timeout=timeout)
            else:
                answer = self.service.embeddings(
                    request, timeout=timeout, cancellation_event=cancellation_event
                )
            count = answer.get("prompt_eval_count", 0) if isinstance(answer, Mapping) else 0
            if type(count) is int and count > 0:
                observe_usage(TokenUsage(prompt_tokens=count, total_tokens=count))
            return answer

        try:
            response = run_metered_batch("", texts, 0, send)
            return _parse_embeddings(response)
        except Exception as exc:
            raise RuntimeError(f"failed to get embedding vectors: {exc}") from exc

    def get_model_name(self) -> str:
        return self.model_name

    def get_dimensions(self) -> int:
        return self.dimensions

    def get_model_id(self) -> str:
        return self.model_id
