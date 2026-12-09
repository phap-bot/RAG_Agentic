"""Tencent Cloud LKEAP RunRerank protocol and TC3 request signing.

Ports ``internal/models/api/tencentlkeap/client.go`` using the request
contract from TencentCloud SDK Go v1.3.103 (Apache-2.0).
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import math
from threading import Event
from typing import Any, Sequence
from urllib.parse import urlsplit

from rag_agentic.models.endpoint import Endpoint, RetryPolicy
from rag_agentic.models.rerank_contracts import ProtocolRerankResult, RerankSettings


DEFAULT_MODEL = "lke-reranker-base"
DEFAULT_REGION = "ap-guangzhou"
ACTION = "RunRerank"
API_VERSION = "2024-05-22"
SERVICE = "lkeap"
REQUEST_TIMEOUT_SECONDS = 60


class TencentCloudTC3Auth:
    """Sign Tencent Cloud JSON API requests with TC3-HMAC-SHA256."""

    def __init__(
        self,
        *,
        secret_id: str,
        secret_key: str,
        host: str,
        region: str = DEFAULT_REGION,
    ) -> None:
        self.secret_id = secret_id.strip()
        self._secret_key = secret_key.strip()
        self.host = host.strip()
        self.region = region.strip() or DEFAULT_REGION

    def headers_for(
        self, body: bytes, *, now: datetime | None = None
    ) -> dict[str, str]:
        current = now or datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        current = current.astimezone(timezone.utc)
        timestamp = str(int(current.timestamp()))
        date = current.strftime("%Y-%m-%d")
        scope = f"{date}/{SERVICE}/tc3_request"
        host = _canonical_host(self.host)
        content_type = "application/json"
        body_hash = hashlib.sha256(body).hexdigest()
        canonical_request = (
            f"POST\n/\n\ncontent-type:{content_type}\n"
            f"host:{host}\n\ncontent-type;host\n{body_hash}"
        )
        string_to_sign = (
            "TC3-HMAC-SHA256\n"
            f"{timestamp}\n{scope}\n"
            f"{hashlib.sha256(canonical_request.encode('utf-8')).hexdigest()}"
        )
        secret_date = _hmac(b"TC3" + self._secret_key.encode("utf-8"), date)
        secret_service = _hmac(secret_date, SERVICE)
        signing_key = _hmac(secret_service, "tc3_request")
        signature = hmac.new(
            signing_key, string_to_sign.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        authorization = (
            f"TC3-HMAC-SHA256 Credential={self.secret_id}/{scope}, "
            f"SignedHeaders=content-type;host, Signature={signature}"
        )
        return {
            "Host": host,
            "Content-Type": content_type,
            "X-TC-Action": ACTION,
            "X-TC-Version": API_VERSION,
            "X-TC-Timestamp": timestamp,
            "X-TC-RequestClient": "SDK_GO_1.3.103",
            "X-TC-Language": "zh-CN",
            "X-TC-Region": self.region,
            "Authorization": authorization,
        }

    def __call__(self, headers: dict[str, str], body: bytes) -> None:
        headers.update(self.headers_for(body))


class LkeapRerankClient:
    """Encode RunRerank and map its positional score list to input docs."""

    def __init__(
        self,
        endpoint: Endpoint,
        settings: RerankSettings,
        *,
        retry: RetryPolicy | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.settings = settings
        self.retry = retry or RetryPolicy(max_retries=0)
        self.endpoint.user_agent = "Go-http-client/1.1"

    def url(self) -> str:
        return self.endpoint.url or self.endpoint.resolve("/")

    def build_request_body(
        self, query: str, documents: Sequence[str]
    ) -> dict[str, Any]:
        return {
            "Query": query,
            "Docs": list(documents),
            "Model": self.endpoint.model.strip() or DEFAULT_MODEL,
        }

    def rerank(
        self,
        query: str,
        documents: Sequence[str],
        *,
        cancellation_event: Event | None = None,
    ) -> list[ProtocolRerankResult]:
        decoded = self.endpoint.post_json_with_retry(
            self.url(),
            self.build_request_body(query, documents),
            retry=self.retry,
            label="LKEAP RunRerank",
            timeout=REQUEST_TIMEOUT_SECONDS,
            cancellation_event=cancellation_event,
        )
        if not isinstance(decoded, dict):
            raise ValueError("decode response: LKEAP response must be an object")
        response = decoded.get("Response")
        scores = response.get("ScoreList") if isinstance(response, dict) else None
        if not isinstance(scores, list) or not scores:
            raise ValueError("LKEAP rerank API returned empty score list")
        if len(scores) != len(documents):
            raise ValueError(
                "LKEAP rerank score count mismatch: got "
                f"{len(scores)} scores for {len(documents)} documents"
            )
        results: list[ProtocolRerankResult] = []
        for index, score in enumerate(scores):
            if score is None:
                raise ValueError(f"LKEAP rerank score is missing for document {index}")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise ValueError(f"decode response: invalid LKEAP score at {index}")
            score = float(score)
            if not math.isfinite(score):
                raise ValueError(f"decode response: invalid LKEAP score at {index}")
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
