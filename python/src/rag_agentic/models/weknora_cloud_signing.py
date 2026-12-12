"""Request signing for the WeKnora Cloud model gateway.

Ports ``internal/models/utils/signer.go``. Each outbound call carries a fresh
request ID, Unix timestamp and nonce. The signature covers the exact encoded
request body, so this signer must run after JSON serialization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import md5
import secrets
import time
from urllib.parse import quote
from uuid import uuid4


_NONCE_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_NONCE_LENGTH = 16


def _rfc3986(value: str) -> str:
    return quote(value, safe="-_.~")


@dataclass(frozen=True)
class WeKnoraCloudSigner:
    """Sign endpoint requests with the tenant AppID and AppSecret."""

    app_id: str
    app_secret: str = field(repr=False)

    def __call__(self, headers: dict[str, str], body: bytes) -> None:
        request_id = str(uuid4())
        timestamp = str(int(time.time()))
        nonce = "".join(
            secrets.choice(_NONCE_ALPHABET) for _ in range(_NONCE_LENGTH)
        )
        body_hash = md5(body if body else b"{}").hexdigest()
        values = {
            "x-appid": self.app_id,
            "x-api-key": self.app_secret,
            "x-request-id": request_id,
            "x-timestamp": timestamp,
            "x-nonce": nonce,
            "body": body_hash,
        }
        canonical = "&".join(
            f"{_rfc3986(key)}={_rfc3986(values[key])}" for key in sorted(values)
        )
        signature = md5(canonical.encode("utf-8")).hexdigest()
        headers.update(
            {
                "X-APPID": self.app_id,
                "X-API-Key": self.app_secret,
                "X-Request-ID": request_id,
                "X-Timestamp": timestamp,
                "X-Nonce": nonce,
                "X-Signature": signature,
            }
        )
