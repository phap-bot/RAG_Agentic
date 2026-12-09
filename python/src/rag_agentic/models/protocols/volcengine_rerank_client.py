"""Volcengine Knowledge Service rerank protocol and IAM V4 signing.

Ports ``internal/models/api/volcengineknowledge/client.go`` and its
``vikingdb-go-sdk`` wire contract; see the repository LICENSE and upstream
SDK's Apache-2.0 license.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import math
from threading import Event
from typing import Any, Sequence
from urllib.parse import urljoin, urlsplit

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


DEFAULT_MODEL = "doubao-seed-rerank"
DEFAULT_REGION = "cn-beijing"
DEFAULT_INSTRUCTION = (
    "Whether the document answers the query "
    "or matches the content retrieval intent"
)
DEFAULT_PATH = "/api/knowledge/service/rerank"
SERVICE_NAME = "air"
SIGNED_HEADERS = "content-type;host;x-content-sha256;x-date"
MAX_SDK_DOCUMENTS_PER_REQUEST = 50
REQUEST_TIMEOUT_SECONDS = 30


class VolcengineKnowledgeIAMAuth:
    """Sign JSON requests with Volcengine's HMAC-SHA256 IAM v4 scheme."""

    def __init__(
        self,
        *,
        access_key: str,
        secret_key: str,
        host: str,
        region: str = DEFAULT_REGION,
        path: str = DEFAULT_PATH,
    ) -> None:
        self.access_key = access_key.strip()
        self._secret_key = secret_key.strip()
        self.host = host.strip()
        self.region = region.strip() or DEFAULT_REGION
        self.path = path or DEFAULT_PATH

    def headers_for(
        self, body: bytes, *, now: datetime | None = None
    ) -> dict[str, str]:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        timestamp = current.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        date = timestamp[:8]
        body_hash = hashlib.sha256(body).hexdigest()
        canonical_host = _canonical_host(self.host)
        canonical_headers = (
            f"content-type:application/json\n"
            f"host:{canonical_host}\n"
            f"x-content-sha256:{body_hash}\n"
            f"x-date:{timestamp}\n"
        )
        canonical_request = (
            f"POST\n{self.path}\n\n{canonical_headers}\n"
            f"{SIGNED_HEADERS}\n{body_hash}"
        )
        canonical_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()
        scope = f"{date}/{self.region}/{SERVICE_NAME}/request"
        string_to_sign = f"HMAC-SHA256\n{timestamp}\n{scope}\n{canonical_hash}"
        signing_key = _hmac(self._secret_key.encode("utf-8"), date)
        signing_key = _hmac(signing_key, self.region)
        signing_key = _hmac(signing_key, SERVICE_NAME)
        signing_key = _hmac(signing_key, "request")
        signature = hmac.new(
            signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        authorization = (
            f"HMAC-SHA256 Credential={self.access_key}/{scope}, "
            f"SignedHeaders={SIGNED_HEADERS}, Signature={signature}"
        )
        return {
            "Host": self.host,
            "Content-Type": "application/json",
            "X-Date": timestamp,
            "X-Content-Sha256": body_hash,
            "Authorization": authorization,
        }

    def __call__(self, headers: dict[str, str], body: bytes) -> None:
        headers.update(self.headers_for(body))


class VolcengineKnowledgeRerankClient:
    """Encode and validate Knowledge Service managed rerank requests."""

    def __init__(
        self,
        endpoint: Endpoint,
        settings: RerankSettings,
        *,
        instruction: str = DEFAULT_INSTRUCTION,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.instruction = instruction.strip() or DEFAULT_INSTRUCTION
        self.retry = retry or RetryPolicy(max_retries=1, base_delay_seconds=0.1)
        self.endpoint.headers = {
            key: value
            for key, value in self.endpoint.headers.items()
            if key.lower() not in {"x-date", "x-content-sha256"}
        }
        self.endpoint.headers.setdefault("Accept", "application/json")
        self.endpoint.user_agent = "vikingdb-go-sdk-knowledge/0.0.11"

    def url(self) -> str:
        return urljoin(self.endpoint.base_url.rstrip("/") + "/", DEFAULT_PATH)

    def build_request_body(
        self, query: str, documents: Sequence[str]
    ) -> dict[str, Any]:
        model = self.endpoint.model.strip() or DEFAULT_MODEL
        return {
            "datas": [{"query": query, "content": document} for document in documents],
            "rerank_model": model,
            "rerank_instruction": self.instruction,
        }

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        if not documents:
            raise ValueError("datas list is empty")
        if len(documents) > MAX_SDK_DOCUMENTS_PER_REQUEST:
            raise ValueError("datas list too large")
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            self.build_request_body(query, documents),
            retry=self.retry,
            label="rerank",
            timeout=REQUEST_TIMEOUT_SECONDS,
            retryable_statuses=frozenset({429, 500, 502, 503, 504}),
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, dict):
            raise ValueError("decode response: Volcengine response must be an object")
        code = decoded.get("code", 0)
        message = decoded.get("message", "")
        if type(code) is not int or not isinstance(message, str):
            raise ValueError("decode response: invalid Volcengine code or message")
        if code != 0:
            raise ValueError(f"volcengine rerank API error {code}: {message}")
        data = decoded.get("data")
        if not isinstance(data, dict):
            raise ValueError("volcengine rerank returned an empty response")
        scores = data.get("scores")
        if not isinstance(scores, list):
            scores = []
        if len(scores) != len(documents):
            raise ValueError(
                "volcengine rerank score count mismatch: got "
                f"{len(scores)} scores for {len(documents)} documents"
            )

        results = []
        for index, score in enumerate(scores):
            if score is None:
                score = 0.0
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"decode response: invalid Volcengine score at {index}")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError(f"decode response: invalid Volcengine score at {index}")
            results.append(ProtocolRerankResult(index, score, documents[index]))
        return results


def _canonical_host(host: str) -> str:
    parsed = urlsplit("//" + host)
    hostname = parsed.hostname or host
    try:
        port = parsed.port
    except ValueError:
        return host
    if port is None or port in (80, 443):
        return hostname
    return f"{hostname}:{port}"


def _hmac(key: bytes, value: str) -> bytes:
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).digest()
