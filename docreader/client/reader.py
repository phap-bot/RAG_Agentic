"""Low-level DocReader gRPC client.

This is the Python counterpart of ``docreader/client`` in the Go repository.
It owns channel construction, TLS/token metadata, message-size limits, and
the generated RPC stub. Domain request/result mapping remains in the higher
level application adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import re
from typing import Iterable, Optional

import grpc

from docreader.proto import docreader_pb2, docreader_pb2_grpc

logger = logging.getLogger(__name__)

DEFAULT_MAX_MESSAGE_SIZE = 50 * 1024 * 1024
GRPC_MESSAGE_ENVELOPE_SLACK = 1 << 20


def max_message_size_from_env() -> int:
    """Return the Go client's MAX_FILE_SIZE_MB-derived message limit."""

    raw = os.getenv("MAX_FILE_SIZE_MB", "")
    if not re.fullmatch(r"[+-]?\d+", raw):
        return DEFAULT_MAX_MESSAGE_SIZE
    try:
        size_mb = int(raw)
    except ValueError:
        return DEFAULT_MAX_MESSAGE_SIZE
    if size_mb <= 0:
        return DEFAULT_MAX_MESSAGE_SIZE
    return size_mb * 1024 * 1024


class _ResourceExhaustedError(grpc.RpcError):
    """Local gRPC status matching the Go client's raw-file size guard."""

    def __init__(self, details: str) -> None:
        self._details = details

    def code(self) -> grpc.StatusCode:
        return grpc.StatusCode.RESOURCE_EXHAUSTED

    def details(self) -> str:
        return self._details

    def __str__(self) -> str:
        return self._details


@dataclass(frozen=True)
class AuthConfig:
    """DocReader gRPC client TLS and bearer-token configuration."""

    tls_enabled: bool = False
    cert_file: str = ""
    key_file: str = ""
    ca_file: str = ""
    server_name: str = ""
    auth_token: str = ""

    @classmethod
    def from_env(cls) -> "AuthConfig":
        """Read the same environment variables as the Go client."""

        return cls(
            tls_enabled=os.getenv("GRPC_TLS_ENABLED", "") == "true",
            cert_file=os.getenv("GRPC_TLS_CERT", ""),
            key_file=os.getenv("GRPC_TLS_KEY", ""),
            ca_file=os.getenv("GRPC_TLS_CA", ""),
            server_name=os.getenv("GRPC_TLS_SERVER_NAME", ""),
            auth_token=os.getenv("GRPC_AUTH_TOKEN", ""),
        )

    @classmethod
    def for_address(cls, addr: str) -> "AuthConfig":
        """Load the bundled credential only for the built-in DocReader host."""

        config = cls.from_env()
        path = os.getenv("DOCREADER_BUNDLED_TOKEN_FILE", "")
        if not path or config.auth_token or addr != "docreader:50051":
            return config

        try:
            token = Path(path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise ValueError(f"read bundled DocReader credential: {exc}") from exc
        if not token:
            raise ValueError("empty bundled DocReader credential")
        return replace(config, auth_token=token)

    def channel_credentials(self) -> Optional[grpc.ChannelCredentials]:
        """Build TLS credentials, or ``None`` for the insecure transport."""

        if not self.tls_enabled:
            return None

        if bool(self.cert_file) != bool(self.key_file):
            raise ValueError(
                "GRPC_TLS_CERT and GRPC_TLS_KEY must be set together for mTLS"
            )

        try:
            root_certificates = Path(self.ca_file).read_bytes() if self.ca_file else None
            certificate_chain = (
                Path(self.cert_file).read_bytes() if self.cert_file else None
            )
            private_key = Path(self.key_file).read_bytes() if self.key_file else None
        except OSError as exc:
            raise ValueError(f"failed to read TLS certificate material: {exc}") from exc
        return grpc.ssl_channel_credentials(
            root_certificates=root_certificates,
            private_key=private_key,
            certificate_chain=certificate_chain,
        )

    def channel_options(self, max_message_size: int) -> list[tuple[str, object]]:
        options: list[tuple[str, object]] = [
            ("grpc.lb_policy_name", "round_robin"),
            ("grpc.max_send_message_length", max_message_size),
            ("grpc.max_receive_message_length", max_message_size),
        ]
        if self.server_name:
            options.append(("grpc.ssl_target_name_override", self.server_name))
        return options

    def metadata(self) -> tuple[tuple[str, str], ...]:
        """Return per-RPC metadata, preserving the Go client's token format."""

        if not self.auth_token:
            return ()
        # The Go implementation attaches the token even when TLS is disabled
        # because RequireTransportSecurity follows TLSEnabled. Preserve the
        # observed wire behavior; tightening it is a separate security task.
        return (("authorization", f"Bearer {self.auth_token}"),)


@dataclass(frozen=True)
class ImageRefInfo:
    """Image metadata exposed by the Go helper (without inline bytes)."""

    filename: str
    original_ref: str
    mime_type: str
    storage_key: str


class DocReaderClient:
    """Low-level client over the generated ``DocReader`` stub."""

    def __init__(
        self,
        addr: str,
        auth_config: Optional[AuthConfig] = None,
        *,
        max_message_size: Optional[int] = None,
        channel: Optional[grpc.Channel] = None,
    ) -> None:
        self.addr = addr
        self.auth_config = auth_config or AuthConfig.for_address(addr)
        self.max_message_size = max_message_size or max_message_size_from_env()
        self.debug = False

        self._channel = channel or self._create_channel()
        self._stub = docreader_pb2_grpc.DocReaderStub(self._channel)

    def _create_channel(self) -> grpc.Channel:
        target = self.addr if self.addr.startswith("dns:///") else f"dns:///{self.addr}"
        options = self.auth_config.channel_options(
            self.max_message_size + GRPC_MESSAGE_ENVELOPE_SLACK
        )
        credentials = self.auth_config.channel_credentials()
        logger.info("Creating DocReader client connecting to %s", self.addr)
        if credentials is None:
            return grpc.insecure_channel(target, options=options)
        return grpc.secure_channel(target, credentials, options=options)

    @property
    def stub(self) -> docreader_pb2_grpc.DocReaderStub:
        return self._stub

    def _metadata(
        self, metadata: Optional[Iterable[tuple[str, str]]]
    ) -> tuple[tuple[str, str], ...]:
        return self.auth_config.metadata() + tuple(metadata or ())

    def _validate_file_content_size(self, request: docreader_pb2.ReadRequest) -> None:
        size = len(request.file_content)
        if size > self.max_message_size:
            raise _ResourceExhaustedError(
                f"docreader file content size {size} exceeds maximum {self.max_message_size}"
            )

    def read(
        self,
        request: docreader_pb2.ReadRequest,
        *,
        timeout: Optional[float] = None,
        metadata: Optional[Iterable[tuple[str, str]]] = None,
    ) -> docreader_pb2.ReadResponse:
        self._validate_file_content_size(request)
        return self._stub.Read(
            request,
            timeout=timeout,
            metadata=self._metadata(metadata),
        )

    def read_stream(
        self,
        request: docreader_pb2.ReadRequest,
        *,
        timeout: Optional[float] = None,
        metadata: Optional[Iterable[tuple[str, str]]] = None,
    ):
        self._validate_file_content_size(request)
        return self._stub.ReadStream(
            request,
            timeout=timeout,
            metadata=self._metadata(metadata),
        )

    def list_engines(
        self,
        request: Optional[docreader_pb2.ListEnginesRequest] = None,
        *,
        timeout: Optional[float] = None,
        metadata: Optional[Iterable[tuple[str, str]]] = None,
    ) -> docreader_pb2.ListEnginesResponse:
        return self._stub.ListEngines(
            request or docreader_pb2.ListEnginesRequest(),
            timeout=timeout,
            metadata=self._metadata(metadata),
        )

    def preprocess_image(
        self,
        image: bytes,
        *,
        timeout: Optional[float] = None,
        metadata: Optional[Iterable[tuple[str, str]]] = None,
    ) -> docreader_pb2.PreprocessImageResponse:
        return self._stub.PreprocessImage(
            docreader_pb2.PreprocessImageRequest(image=image),
            timeout=timeout,
            metadata=self._metadata(metadata),
        )

    def get_info(
        self,
        *,
        timeout: Optional[float] = None,
        metadata: Optional[Iterable[tuple[str, str]]] = None,
    ) -> docreader_pb2.GetInfoResponse:
        return self._stub.GetInfo(
            docreader_pb2.GetInfoRequest(),
            timeout=timeout,
            metadata=self._metadata(metadata),
        )

    def close(self) -> None:
        logger.info("Closing DocReader client connection")
        self._channel.close()

    def set_debug(self, debug: bool) -> None:
        self.debug = debug

    def log(self, level: str, message: str, *args: object) -> None:
        if level == "DEBUG" and not self.debug:
            return
        logger.log(getattr(logging, level.upper(), logging.INFO), message, *args)


def image_refs_from_response(
    response: Optional[docreader_pb2.ReadResponse],
) -> Optional[list[ImageRefInfo]]:
    """Extract image references using the same fields as the Go helper."""

    if response is None or not response.image_refs:
        return None
    return [
        ImageRefInfo(
            filename=ref.filename,
            original_ref=ref.original_ref,
            mime_type=ref.mime_type,
            storage_key=ref.storage_key,
        )
        for ref in response.image_refs
    ]
