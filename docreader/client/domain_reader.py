"""Domain adapter for the DocReader gRPC transport.

This is the Python counterpart of
``internal/infrastructure/docparser.GRPCDocumentReader``.  It maps the
transport protobuf messages to the transport-agnostic request/result shapes
used by the future Python ingestion application.  Channel construction stays
in :mod:`docreader.client.reader`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
from typing import Any, Optional, Protocol, runtime_checkable

import grpc

from docreader.proto import docreader_pb2

from .reader import AuthConfig, DocReaderClient

RECONNECT_PROBE_TIMEOUT_SECONDS = 5.0


class DocReaderError(RuntimeError):
    """Base error for the domain adapter."""


class DocReaderUnavailableError(DocReaderError):
    """The adapter has no active gRPC connection."""


class DocReaderProtocolError(DocReaderError):
    """The remote service returned an invalid stream or payload."""


class DocReaderRPCError(DocReaderError):
    """An RPC failed while preserving the original gRPC status."""

    def __init__(self, message: str, cause: BaseException) -> None:
        super().__init__(f"{message}: {cause}")
        self.cause = cause

    def code(self):
        code = getattr(self.cause, "code", None)
        return code() if callable(code) else None


@dataclass
class ReadRequest:
    file_content: bytes = b""
    file_name: str = ""
    file_type: str = ""
    url: str = ""
    title: str = ""
    parser_engine: str = ""
    request_id: str = ""
    parser_engine_overrides: dict[str, str] = field(default_factory=dict)


@dataclass
class ImageRef:
    filename: str = ""
    original_ref: str = ""
    mime_type: str = ""
    storage_key: str = ""
    image_data: bytes = b""
    is_original: bool = False


@dataclass
class ReadResult:
    markdown_content: str = ""
    image_refs: Optional[list[ImageRef]] = None
    image_dir_path: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    error: str = ""
    is_audio: bool = False
    audio_data: bytes = b""
    source_blocks: Optional[list[dict[str, Any]]] = None


@dataclass(frozen=True)
class ParserEngineInfo:
    name: str
    description: str
    file_types: list[str]
    available: bool
    unavailable_reason: str = ""


@runtime_checkable
class DocReader(Protocol):
    """Core document-reader contract ported from Go's ``interfaces.DocReader``."""

    def read(
        self, request: ReadRequest, *, timeout: Optional[float] = None
    ) -> ReadResult:
        ...


@runtime_checkable
class DocumentReader(DocReader, Protocol):
    """Reader contract with lifecycle and remote-engine discovery operations."""

    def reconnect(self, addr: str) -> None:
        ...

    def is_connected(self) -> bool:
        ...

    def list_engines(
        self,
        overrides: Optional[dict[str, str]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> list[ParserEngineInfo]:
        ...

    def preprocess_image(
        self, image: bytes, *, timeout: Optional[float] = None
    ) -> tuple[bytes, bool]:
        """Return corrected bytes, or an ordinary fallback verdict."""
        ...


def _source_blocks_from_proto(
    blocks: list[docreader_pb2.SourceBlock],
) -> Optional[list[dict[str, Any]]]:
    """Decode valid source blocks, preserving Go's nil/empty distinction."""

    if not blocks:
        return None

    return _source_blocks_from_wire(
        [
            {
                "start": block.start,
                "end": block.end,
                "locator_json": block.locator_json,
            }
            for block in blocks
        ]
    )


def _source_blocks_from_wire(
    blocks: list[dict[str, Any]],
) -> Optional[list[dict[str, Any]]]:
    """Decode HTTP wire source blocks with the same rules as protobuf blocks."""

    if not blocks:
        return None

    result: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        start = block.get("start")
        end = block.get("end")
        locator_json = block.get("locator_json")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or end <= start
            or not locator_json
        ):
            continue
        try:
            locator = json.loads(locator_json)
        except (TypeError, ValueError):
            continue
        if not isinstance(locator, dict) or not isinstance(locator.get("type"), str):
            continue
        if not locator["type"]:
            continue
        result.append(
            {
                "start": start,
                "end": end,
                "locator": locator,
            }
        )
    return result


def _image_ref_from_proto(image: docreader_pb2.ImageRef) -> ImageRef:
    return ImageRef(
        filename=image.filename,
        original_ref=image.original_ref,
        mime_type=image.mime_type,
        storage_key=image.storage_key,
        image_data=image.image_data,
    )


class GRPCDocumentReader:
    """Transport-agnostic document reader backed by the gRPC client."""

    def __init__(
        self,
        addr: str = "",
        *,
        auth_config: Optional[AuthConfig] = None,
        client: Optional[DocReaderClient] = None,
    ) -> None:
        self._lock = threading.RLock()
        addr = addr.strip()
        self.addr = addr
        self._auth_config = auth_config
        self._client = client
        self._closed = False
        if self._client is None and addr:
            self._client = DocReaderClient(addr, auth_config)

    def _current_client(self) -> Optional[DocReaderClient]:
        with self._lock:
            return self._client

    def reconnect(self, addr: str) -> None:
        addr = addr.strip()
        if not addr:
            raise ValueError("docreader address cannot be empty")

        with self._lock:
            if self._closed:
                raise RuntimeError("docreader client is closed")

        candidate = DocReaderClient(addr, self._auth_config)
        try:
            try:
                candidate.list_engines(
                    docreader_pb2.ListEnginesRequest(),
                    timeout=RECONNECT_PROBE_TIMEOUT_SECONDS,
                )
            except grpc.RpcError as exc:
                # Older DocReader servers lack ListEngines, but that response
                # still proves the endpoint accepted the authenticated RPC.
                if exc.code() != grpc.StatusCode.UNIMPLEMENTED:
                    raise DocReaderRPCError("docreader probe failed", exc) from exc

            with self._lock:
                if self._closed:
                    raise RuntimeError("docreader client is closed")
                old_client = self._client
                self._client = candidate
                self.addr = addr
        except Exception:
            candidate.close()
            raise

        if old_client is not None:
            try:
                old_client.close()
            except Exception:
                # The new connection is already active; closing the retired
                # connection is best effort, matching the Go adapter.
                pass

    def is_connected(self) -> bool:
        with self._lock:
            return self._client is not None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            client = self._client
            self._client = None
            self.addr = ""
        if client is not None:
            client.close()

    @staticmethod
    def _proto_request(request: ReadRequest) -> docreader_pb2.ReadRequest:
        if request is None:
            raise TypeError("request must not be None")
        return docreader_pb2.ReadRequest(
            file_content=request.file_content,
            file_name=request.file_name,
            file_type=request.file_type,
            url=request.url,
            title=request.title,
            request_id=request.request_id,
            config=docreader_pb2.ReadConfig(
                parser_engine=request.parser_engine,
                parser_engine_overrides=request.parser_engine_overrides or {},
            ),
        )

    @staticmethod
    def _require_client(client: Optional[DocReaderClient]) -> DocReaderClient:
        if client is None:
            raise DocReaderUnavailableError("docreader service not connected")
        return client

    def read(
        self, request: ReadRequest, *, timeout: Optional[float] = None
    ) -> ReadResult:
        client = self._require_client(self._current_client())
        proto_request = self._proto_request(request)
        try:
            return self._read_stream(client, proto_request, timeout=timeout)
        except DocReaderRPCError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                return self._read_unary(client, proto_request, timeout=timeout)
            raise

    @staticmethod
    def _read_stream(
        client: DocReaderClient,
        request: docreader_pb2.ReadRequest,
        *,
        timeout: Optional[float],
    ) -> ReadResult:
        try:
            stream = client.read_stream(request, timeout=timeout)
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC ReadStream failed", exc) from exc

        result = ReadResult()
        got_meta = False
        try:
            for frame in stream:
                payload = frame.WhichOneof("payload")
                if payload == "meta":
                    meta = frame.meta
                    got_meta = True
                    result.markdown_content = meta.markdown_content
                    result.image_dir_path = meta.image_dir_path
                    result.metadata = dict(meta.metadata)
                    result.error = meta.error
                    result.source_blocks = _source_blocks_from_proto(
                        list(meta.source_blocks)
                    )
                    if meta.image_count > 0:
                        result.image_refs = []
                    continue
                if payload == "image":
                    if result.image_refs is None:
                        result.image_refs = []
                    result.image_refs.append(_image_ref_from_proto(frame.image))
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC ReadStream recv failed", exc) from exc

        if not got_meta:
            raise DocReaderProtocolError("gRPC ReadStream returned no metadata frame")
        return result

    @staticmethod
    def _read_unary(
        client: DocReaderClient,
        request: docreader_pb2.ReadRequest,
        *,
        timeout: Optional[float],
    ) -> ReadResult:
        try:
            response = client.read(request, timeout=timeout)
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC Read failed", exc) from exc

        image_refs = None
        if response.image_refs:
            image_refs = [_image_ref_from_proto(image) for image in response.image_refs]
        return ReadResult(
            markdown_content=response.markdown_content,
            image_refs=image_refs,
            image_dir_path=response.image_dir_path,
            metadata=dict(response.metadata),
            error=response.error,
            source_blocks=_source_blocks_from_proto(list(response.source_blocks)),
        )

    def list_engines(
        self,
        overrides: Optional[dict[str, str]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> list[ParserEngineInfo]:
        client = self._require_client(self._current_client())
        try:
            response = client.list_engines(
                docreader_pb2.ListEnginesRequest(
                    config_overrides=overrides or {},
                ),
                timeout=timeout,
            )
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC ListEngines failed", exc) from exc
        return [
            ParserEngineInfo(
                name=engine.name,
                description=engine.description,
                file_types=list(engine.file_types),
                available=engine.available,
                unavailable_reason=engine.unavailable_reason,
            )
            for engine in response.engines
        ]

    def preprocess_image(
        self, image: bytes, *, timeout: Optional[float] = None
    ) -> tuple[bytes, bool]:
        client = self._require_client(self._current_client())
        try:
            response = client.preprocess_image(image, timeout=timeout)
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC PreprocessImage failed", exc) from exc
        if response.fallback_needed or not response.image:
            return b"", True
        return bytes(response.image), False

    def get_version_info(
        self, *, timeout: Optional[float] = None
    ) -> tuple[str, str]:
        """Query the connected gRPC reader's build identity."""

        client = self._require_client(self._current_client())
        try:
            response = client.get_info(timeout=timeout)
        except grpc.RpcError as exc:
            raise DocReaderRPCError("gRPC GetInfo failed", exc) from exc
        return response.version, response.commit_id
