"""SSRF-safe availability probes for Go-compatible parser engines."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from rag_agentic.models.http_transport import (
    HTTPClientConfig,
    HTTPError,
    SSRFHTTPClient,
)
from rag_agentic.models.security import validate_url_for_ssrf


MINERU_CLOUD_BASE_URL = "https://mineru.net/api/v4"


def default_parser_engine_availability_probes(
    http_client: SSRFHTTPClient | None = None,
) -> dict[str, Callable[[Mapping[str, str]], tuple[bool, str]]]:
    """Return the configured engine checks, sharing a redirect-safe client."""
    client = http_client or SSRFHTTPClient(
        HTTPClientConfig(timeout=10, max_redirects=5)
    )
    return {
        "mineru": lambda values: ping_mineru(
            values.get("mineru_endpoint", ""),
            values.get("mineru_server_api_key", ""),
            http_client=client,
        ),
        "mineru_cloud": lambda values: ping_mineru_cloud(
            values.get("mineru_api_key", ""), http_client=client
        ),
        "paddleocr_vl": lambda values: ping_paddleocr_vl(
            values.get("paddleocr_vl_endpoint", ""), http_client=client
        ),
    }


def ping_mineru(
    endpoint: str,
    api_key: str = "",
    *,
    http_client: SSRFHTTPClient | None = None,
) -> tuple[bool, str]:
    """Probe legacy, Jobs v1, and Tasks v2 MinerU service APIs."""
    endpoint = endpoint.rstrip("/")
    if not endpoint:
        return False, "未配置 MinerU 端点"
    try:
        validate_url_for_ssrf(endpoint)
    except ValueError as error:
        return False, f"MinerU URL blocked by SSRF check: {error}"

    client = http_client or SSRFHTTPClient(HTTPClientConfig(timeout=5, max_redirects=5))
    headers = _bearer_headers(api_key)
    try:
        status, body = _request_status(
            client, "GET", endpoint + "/v1/health", headers=headers, timeout=5
        )
    except Exception as error:
        return False, f"MinerU 服务不可用: MinerU service unreachable: {error}"

    protocol = "legacy"
    if status == 200:
        try:
            health = json.loads(body)
        except (json.JSONDecodeError, TypeError):
            return False, (
                "MinerU 服务不可用: unexpected /v1/health response: "
                f"{_truncate(body, 300)}"
            )
        if not isinstance(health, dict) or health.get("status") != "ok":
            return False, (
                "MinerU 服务不可用: unexpected /v1/health response: "
                f"{_truncate(body, 300)}"
            )
        features = health.get("features")
        formats = features.get("task_output_formats") if isinstance(features, dict) else None
        if formats is not None:
            if not isinstance(formats, list) or "default" not in formats:
                return False, "MinerU 服务不可用: MinerU Tasks does not advertise default output"
            protocol = "tasks"
        else:
            version = health.get("version", "")
            parts = str(version).removeprefix("v").split(".")
            if len(parts) >= 2:
                try:
                    if int(parts[0]) == 4 and int(parts[1]) >= 1:
                        protocol = "tasks"
                    else:
                        protocol = "v1"
                except ValueError:
                    protocol = "v1"
            else:
                protocol = "v1"
    elif status == 401:
        if not api_key.strip():
            return False, (
                "MinerU 服务不可用: MinerU service requires authentication, "
                "please configure API key"
            )
        message = _mineru_error_message(body)
        if message:
            detail = f"MinerU authentication failed (status {status}): {message}"
            return False, f"MinerU 服务不可用: {detail}"
        return False, (
            f"MinerU 服务不可用: MinerU /v1/health status {status}: "
            f"{_truncate(body, 300)}"
        )
    elif status in (404, 405):
        protocol = "legacy"
    else:
        message = _mineru_error_message(body)
        if message:
            detail = f"MinerU service not ready (status {status}): {message}"
            return False, f"MinerU 服务不可用: {detail}"
        return False, (
            f"MinerU 服务不可用: MinerU /v1/health status {status}: "
            f"{_truncate(body, 300)}"
        )

    if protocol == "legacy":
        try:
            legacy_status, _ = _request_status(
                client, "GET", endpoint + "/docs", headers=headers, timeout=5
            )
        except Exception as error:
            return False, f"MinerU 服务不可达: {error}"
        if legacy_status >= 400:
            return False, f"MinerU 服务返回状态 {legacy_status}"
        return True, ""

    probe_path = "/v1/usage" if protocol == "tasks" else "/v1/parse/jobs?limit=1"
    try:
        auth_status, _ = _request_status(
            client, "GET", endpoint + probe_path, headers=headers, timeout=5
        )
    except Exception as error:
        return False, f"MinerU 服务不可达: {error}"
    if auth_status == 401:
        if not api_key.strip():
            return False, "MinerU 服务已启用鉴权，请配置 API Key"
        return False, "MinerU API Key 无效"
    if auth_status != 200:
        return False, f"MinerU 鉴权检查返回状态 {auth_status}，无法验证 API Key"
    return True, ""


def ping_mineru_cloud(
    api_key: str, *, http_client: SSRFHTTPClient | None = None
) -> tuple[bool, str]:
    """Probe MinerU Cloud with its read-only empty-file-URL request."""
    api_key = api_key.strip()
    if not api_key:
        return False, "未配置 MinerU Cloud API Key"
    client = http_client or SSRFHTTPClient(
        HTTPClientConfig(timeout=10, max_redirects=5)
    )
    try:
        status, _ = _request_status(
            client,
            "POST",
            MINERU_CLOUD_BASE_URL + "/file-urls/batch",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            body=b'{"files":[],"model_version":"pipeline"}',
            timeout=10,
        )
    except Exception as error:
        return False, f"MinerU Cloud 不可达: {error}"
    if status in (401, 403):
        return False, "MinerU Cloud API Key 无效"
    return True, ""


def ping_paddleocr_vl(
    endpoint: str, *, http_client: SSRFHTTPClient | None = None
) -> tuple[bool, str]:
    """Probe PaddleOCR-VL; routed 4xx responses indicate a live service."""
    endpoint = endpoint.rstrip("/")
    if not endpoint:
        return False, "未配置 PaddleOCR-VL 端点"
    try:
        validate_url_for_ssrf(endpoint)
    except ValueError as error:
        return False, f"PaddleOCR-VL 端点未通过 SSRF 校验: {error}"
    client = http_client or SSRFHTTPClient(HTTPClientConfig(timeout=5, max_redirects=5))
    try:
        status, _ = _request_status(
            client, "GET", endpoint + "/layout-parsing", timeout=5
        )
    except HTTPError as error:
        if error.status >= 500:
            return False, f"PaddleOCR-VL 服务返回状态 {error.status}"
        return True, ""
    except Exception as error:
        return False, f"PaddleOCR-VL 服务不可达: {error}"
    if status >= 500:
        return False, f"PaddleOCR-VL 服务返回状态 {status}"
    return True, ""


def _bearer_headers(api_key: str) -> dict[str, str]:
    key = api_key.strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _request_status(
    client: SSRFHTTPClient,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    timeout: float,
) -> tuple[int, str]:
    try:
        response = client.request(
            method, url, headers=headers, body=body, timeout=timeout
        )
    except HTTPError as error:
        return error.status, error.body
    try:
        return response.status, response.read(64 << 10).decode("utf-8", errors="replace")
    finally:
        response.close()


def _mineru_error_message(body: str) -> str:
    try:
        value: Any = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return ""
    if not isinstance(value, dict):
        return ""
    error = value.get("error")
    if not isinstance(error, dict):
        return ""
    code = str(error.get("code") or "")
    message = str(error.get("message") or "")
    if code and message:
        return f"{code}: {message}"
    return message or code


def _truncate(value: str, size: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= size:
        return value
    return encoded[:size].decode("utf-8", errors="ignore")


__all__ = [
    "MINERU_CLOUD_BASE_URL",
    "default_parser_engine_availability_probes",
    "ping_mineru",
    "ping_mineru_cloud",
    "ping_paddleocr_vl",
]
