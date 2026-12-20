"""Protocol-neutral contracts for remote embedding clients.

Ported from ``internal/models/api/embeddings.go`` and
``internal/models/api/embeddings_settings.go`` (Tencent/WeKnora; see LICENSE).
Provider adapters consume these settings so vendor wire details stay out of
the shared batch and model-runtime layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import base64
from typing import Sequence


class EmbeddingAPI(str):
    """Embedding protocol identifier; unknown values remain representable."""

    OPENAI: EmbeddingAPI
    DASHSCOPE: EmbeddingAPI
    ARK: EmbeddingAPI
    GOOGLE: EmbeddingAPI

    def known(self) -> bool:
        return self in {
            self.OPENAI,
            self.DASHSCOPE,
            self.ARK,
            self.GOOGLE,
        }


EmbeddingAPI.OPENAI = EmbeddingAPI("openai-embeddings")
EmbeddingAPI.DASHSCOPE = EmbeddingAPI("dashscope-embeddings")
EmbeddingAPI.ARK = EmbeddingAPI("ark-embeddings")
EmbeddingAPI.GOOGLE = EmbeddingAPI("google-embeddings")


class EmbedInputType(str):
    DOCUMENT: EmbedInputType
    QUERY: EmbedInputType


EmbedInputType.DOCUMENT = EmbedInputType("document")
EmbedInputType.QUERY = EmbedInputType("query")


@dataclass(frozen=True)
class EmbeddingImage:
    data: bytes
    mime_type: str

    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{self.base64()}"


@dataclass(frozen=True)
class ImageInputLimits:
    """Documented image limits for an endpoint; zero means unspecified."""

    max_bytes: int = 0
    mime_types: tuple[str, ...] = ()

    def check(self, image: EmbeddingImage) -> None:
        if not image.data:
            raise ValueError("image is empty")
        if self.max_bytes > 0 and len(image.data) > self.max_bytes:
            raise ValueError(
                f"image is {len(image.data)} bytes; the limit is {self.max_bytes}"
            )
        if self.mime_types and image.mime_type not in self.mime_types:
            raise ValueError(
                f"image type {image.mime_type!r} is not one of {list(self.mime_types)!r}"
            )


@dataclass(frozen=True)
class BatchLimits:
    """Documented per-request limits; zero or negative means unspecified."""

    max_items: int = 0
    max_item_runes: int = 0
    max_total_runes: int = 0


@dataclass(frozen=True)
class EmbeddingBatch:
    start: int
    items: list[str]


@dataclass
class EmbeddingsSettings:
    """Fully resolved protocol capabilities for one embedding model."""

    api: EmbeddingAPI | str = ""
    path: str = ""
    send_encoding_format: bool = False
    dimensions_field: str = ""
    truncate_field: str = ""
    truncate_value: str = ""
    input_type_field: str = ""
    input_type_values: dict[str, str] = field(default_factory=dict)
    max_batch_size: int = 0
    max_input_chars: int = 0
    accepts_truncate_prompt_tokens: bool = False
    truncate_prompt_tokens: int = 0
    request_timeout_seconds: int = 60
    extra_body: dict[str, object] = field(default_factory=dict)
    image_field: str = ""
    max_image_batch_size: int = 0
    max_image_bytes: int = 0
    image_mime_types: list[str] = field(default_factory=list)
    image_format: str = ""
    image_prompt: str = ""
    text_as_messages: bool = False
    batch_messages: bool = False

    @classmethod
    def default(cls) -> EmbeddingsSettings:
        """Return the protocol baseline with the legacy 60-second timeout."""
        return cls()

    def openai_image_format(self) -> str:
        if self.image_format == "messages":
            return "messages"
        if self.image_field:
            return "object"
        return ""

    def batch_limits(self) -> BatchLimits:
        max_items = self.max_batch_size
        if self.text_as_messages and not self.batch_messages:
            max_items = 1
        return BatchLimits(
            max_items=max_items,
            max_item_runes=self.max_input_chars,
        )

    def image_batch_limit(self) -> int:
        if self.openai_image_format() == "messages" and not self.batch_messages:
            return 1
        return self.max_image_batch_size if self.max_image_batch_size > 0 else 1

    def input_type_value(self, kind: EmbedInputType | str) -> str:
        if not self.input_type_field:
            return ""
        value = str(kind)
        return self.input_type_values.get(value, value)


def split_batches(
    items: Sequence[str],
    fixed_runes: int = 0,
    limits: BatchLimits = BatchLimits(),
) -> list[EmbeddingBatch]:
    """Split strings within vendor item/character limits, preserving order.

    ``fixed_runes`` is charged to every batch (for example, a repeated query).
    Python string length counts Unicode code points, matching Go's UTF-8 rune
    count used by the source implementation.
    """
    if limits.max_total_runes > 0 and fixed_runes >= limits.max_total_runes:
        raise ValueError(
            f"query is {fixed_runes} characters; the request budget is "
            f"{limits.max_total_runes} and must also fit a document"
        )

    sizes = [len(item) for item in items]
    for index, size in enumerate(sizes):
        if limits.max_item_runes > 0 and size > limits.max_item_runes:
            raise ValueError(
                f"document at index {index} is {size} characters; "
                f"the per-document limit is {limits.max_item_runes}"
            )
        if limits.max_total_runes > 0 and fixed_runes + size > limits.max_total_runes:
            raise ValueError(
                f"document at index {index} is {size} characters; it does not fit "
                f"beside a {fixed_runes}-character query in the "
                f"{limits.max_total_runes}-character request budget"
            )

    if not items:
        return []
    if limits.max_items <= 0 and limits.max_total_runes <= 0:
        return [EmbeddingBatch(0, list(items))]

    batches: list[EmbeddingBatch] = []
    start, total = 0, fixed_runes
    for index, size in enumerate(sizes):
        full = limits.max_items > 0 and index - start == limits.max_items
        over = limits.max_total_runes > 0 and total + size > limits.max_total_runes
        if index > start and (full or over):
            batches.append(EmbeddingBatch(start, list(items[start:index])))
            start, total = index, fixed_runes
        total += size
    batches.append(EmbeddingBatch(start, list(items[start:])))
    return batches


def place_embeddings(
    want: int, indexed_vectors: Sequence[tuple[int | None, list[float]]]
) -> list[list[float]]:
    """Restore vendor response order and reject missing or duplicated vectors.

    Some gateways number one request as a slice of a server-side merged
    request. When exactly ``want`` vectors form one contiguous positive index
    run, rebase that run to zero as the Go contract does.
    """
    got = len(indexed_vectors)
    indices = [
        index if index is not None else position
        for position, (index, _) in enumerate(indexed_vectors)
    ]
    vectors = [vector for _, vector in indexed_vectors]
    if got == want and got > 0 and min(indices) > 0:
        seen_indices = set()
        for index in indices:
            if index in seen_indices:
                raise ValueError(f"embedding index {index} returned twice")
            seen_indices.add(index)
        if max(indices) - min(indices) + 1 == want:
            offset = min(indices)
        else:
            offset = 0
    else:
        offset = 0

    output: list[list[float] | None] = [None] * want
    for index, vector in zip(indices, vectors, strict=True):
        if type(index) is not int or not -(1 << 63) <= index <= (1 << 63) - 1:
            raise ValueError("embedding index must be a 64-bit integer")
        rebased = index - offset
        if rebased < 0 or rebased >= want:
            raise ValueError(f"embedding index {index} out of range for {want} inputs")
        if output[rebased] is not None:
            raise ValueError(f"embedding index {index} returned twice")
        output[rebased] = vector
    for index, vector in enumerate(output):
        if not vector:
            raise ValueError(f"no embedding returned for input {index} of {want}")
    return [vector for vector in output if vector is not None]
