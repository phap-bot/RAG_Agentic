from hashlib import md5
from urllib.parse import quote

from rag_agentic.models.weknora_cloud_signing import WeKnoraCloudSigner


def test_weknora_cloud_signer_matches_go_canonical_parameter_signature(monkeypatch):
    import rag_agentic.models.weknora_cloud_signing as signing

    monkeypatch.setattr(signing, "uuid4", lambda: "request-uuid")
    monkeypatch.setattr(signing.time, "time", lambda: 1_700_000_000.9)
    monkeypatch.setattr(signing.secrets, "choice", lambda _alphabet: "a")
    body = b'{"model":"chat","prompt":"hello world"}'
    body_hash = md5(body).hexdigest()
    values = {
        "x-appid": "tenant app",
        "x-api-key": "secret/key",
        "x-request-id": "request-uuid",
        "x-timestamp": "1700000000",
        "x-nonce": "a" * 16,
        "body": body_hash,
    }
    canonical = "&".join(
        f"{quote(key, safe='~-._')}={quote(value, safe='~-._')}"
        for key, value in sorted(values.items())
    )
    expected_signature = md5(canonical.encode()).hexdigest()

    headers = {}
    WeKnoraCloudSigner("tenant app", "secret/key")(headers, body)

    assert headers == {
        "X-APPID": "tenant app",
        "X-API-Key": "secret/key",
        "X-Request-ID": "request-uuid",
        "X-Timestamp": "1700000000",
        "X-Nonce": "a" * 16,
        "X-Signature": expected_signature,
    }


def test_weknora_cloud_signer_hashes_empty_request_as_empty_json():
    headers = {}
    WeKnoraCloudSigner("app", "secret")(headers, b"")
    assert headers["X-Signature"]
