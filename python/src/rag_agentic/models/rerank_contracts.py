"""Protocol-neutral rerank settings and result contracts.

Ports ``internal/models/api/rerank_settings.go`` and ``rerank.go`` from the
upstream Go backend. Vendor clients receive resolved facts instead of
provider-specific branches.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rag_agentic.models.embedding_contracts import BatchLimits


@dataclass
class RerankSettings:
    path: str = ""
    send_top_n: bool = False
    send_return_documents: bool = False
    score_scale: str = "probability"
    truncate: str = ""
    max_documents: int = 0
    max_query_chars: int = 0
    max_document_chars: int = 0
    max_request_chars: int = 0
    max_concurrency: int = 0
    request_timeout_seconds: int = 60
    accepts_truncate_prompt_tokens: bool = False
    truncate_prompt_tokens: int = 0
    unsupported_reason: str = ""
    extra_body: dict[str, object] = field(default_factory=dict)
    image_field: str = ""
    max_image_batch_size: int = 0
    max_image_bytes: int = 0
    image_mime_types: list[str] = field(default_factory=list)

    def batch_limits(self) -> BatchLimits:
        return BatchLimits(
            max_items=self.max_documents,
            max_item_runes=self.max_document_chars,
            max_total_runes=self.max_request_chars,
        )


@dataclass(frozen=True)
class ProtocolRerankResult:
    index: int
    score: float
    text: str = ""


@dataclass(frozen=True)
class DocumentInfo:
    text: str


@dataclass(frozen=True)
class RankResult:
    index: int
    document: DocumentInfo
    relevance_score: float
