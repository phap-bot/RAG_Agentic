"""Python client for the DocReader gRPC contract."""

from .reader import (
    AuthConfig,
    DocReaderClient,
    ImageRefInfo,
    image_refs_from_response,
    max_message_size_from_env,
)
from .domain_reader import (
    DocReaderError,
    DocReader,
    DocumentReader,
    DocReaderProtocolError,
    DocReaderRPCError,
    DocReaderUnavailableError,
    GRPCDocumentReader,
    ImageRef,
    ParserEngineInfo,
    ReadRequest,
    ReadResult,
)
from .http_reader import DocReaderHTTPError, HTTPDocumentReader
from .factory import create_document_reader
from .failure import (
    DOCREADER_PARSE_FAILED,
    DOCREADER_TIMEOUT,
    DOCREADER_UNAVAILABLE,
    DocReaderFailure,
    classify_docreader_failure,
)
from .call import (
    DEFAULT_DOCREADER_TIMEOUT_SECONDS,
    DocReaderCallTimeoutError,
    read_with_timeout,
)
from .engine_catalog import merge_engine_catalog
from .weknoracloud import WeKnoraCloudSignedDocumentReader


def __getattr__(name):
    """Load parser dispatch lazily to avoid the client/parser import cycle."""

    if name in {"RoutedDocumentReader", "create_routed_document_reader"}:
        from .dispatch import RoutedDocumentReader, create_routed_document_reader

        return {
            "RoutedDocumentReader": RoutedDocumentReader,
            "create_routed_document_reader": create_routed_document_reader,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AuthConfig",
    "DocReaderError",
    "DocReaderHTTPError",
    "DocReader",
    "DocumentReader",
    "DocReaderClient",
    "DocReaderProtocolError",
    "DocReaderRPCError",
    "DocReaderUnavailableError",
    "GRPCDocumentReader",
    "HTTPDocumentReader",
    "create_document_reader",
    "DOCREADER_PARSE_FAILED",
    "DOCREADER_TIMEOUT",
    "DOCREADER_UNAVAILABLE",
    "DocReaderFailure",
    "classify_docreader_failure",
    "DEFAULT_DOCREADER_TIMEOUT_SECONDS",
    "DocReaderCallTimeoutError",
    "read_with_timeout",
    "merge_engine_catalog",
    "RoutedDocumentReader",
    "create_routed_document_reader",
    "WeKnoraCloudSignedDocumentReader",
    "ImageRef",
    "ImageRefInfo",
    "image_refs_from_response",
    "max_message_size_from_env",
    "ParserEngineInfo",
    "ReadRequest",
    "ReadResult",
]
