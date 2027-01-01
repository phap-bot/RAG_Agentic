"""HTTP lifecycle and NDJSON operations for the local Ollama service.

The chat-specific service behavior is ported from
``internal/models/utils/ollama/ollama.go`` (see the repository LICENSE).
Embedding and generate operations remain owned by their own migration units.
"""

from __future__ import annotations

import http.client
import json
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event, Lock, Thread
from typing import Any, Callable, Iterator, Mapping
from urllib.parse import urljoin, urlsplit


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_CONNECT_TIMEOUT = 10.0
MAX_REDIRECTS = 10
_RFC3339_PATTERN = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})$"
)


@dataclass(frozen=True, slots=True)
class OllamaModelInfo:
    """The stable model inventory fields exposed by Go's Ollama service."""

    name: str
    size: int
    digest: str
    modified_at: datetime


class OllamaHTTPError(RuntimeError):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(f"Ollama API request failed with status {status}: {message}")


class OllamaRequestCancelled(RuntimeError):
    """Raised when an in-flight Ollama request is cancelled by its caller."""


class OllamaService:
    """Manage Ollama availability and chat model lifecycle."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        optional: bool | None = None,
        connect_timeout: float = DEFAULT_CONNECT_TIMEOUT,
    ):
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        ).rstrip("/")
        self.optional = (
            os.getenv("OLLAMA_OPTIONAL") == "true" if optional is None else optional
        )
        self.connect_timeout = connect_timeout
        self._available = False
        self._availability_lock = Lock()

    @property
    def is_available(self) -> bool:
        with self._availability_lock:
            return self._available

    def get_version(
        self,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> str:
        """Return the Ollama version, or ``unavailable`` in optional mode."""
        if not self.is_available and self.optional:
            return "unavailable"
        raw = self._request_bytes(
            "GET", "/api/version", timeout=timeout,
            cancellation_event=cancellation_event,
        )
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"failed to get Ollama version: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Ollama version response must be an object")
        version = payload.get("version", "")
        if not isinstance(version, str):
            raise ValueError("Ollama version response contains an invalid version")
        return version

    def create_model(
        self,
        name: str,
        modelfile: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        """Create a model from the supplied Modelfile template."""
        self._consume_progress(
            "/api/create",
            {"model": name, "template": modelfile},
            timeout=timeout,
            cancellation_event=cancellation_event,
            operation="create model",
        )

    def get_model_info(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> dict[str, Any]:
        """Return the Ollama ``/api/show`` response as decoded JSON."""
        raw = self._request_bytes(
            "POST", "/api/show",
            {
                "model": "", "system": "", "template": "", "verbose": False,
                "options": None, "name": model_name,
            },
            timeout=timeout,
            cancellation_event=cancellation_event,
        )
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"failed to get model information: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Ollama model information must be an object")
        return payload

    def list_models(
        self,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> list[str]:
        """List installed model names in the order returned by Ollama."""
        models = self._list_model_payload(timeout, cancellation_event)
        names = []
        for index, model in enumerate(models):
            name = model.get("name") or ""
            if not isinstance(name, str):
                raise ValueError(f"Ollama model at index {index} has an invalid name")
            names.append(name)
        return names

    def list_models_detailed(
        self,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> list[OllamaModelInfo]:
        """List installed models with the fields returned by Go's info type."""
        models = self._list_model_payload(timeout, cancellation_event)
        result: list[OllamaModelInfo] = []
        for index, model in enumerate(models):
            try:
                _validate_list_model(model)
                name = model.get("name") or ""
                size = model.get("size") or 0
                digest = model.get("digest") or ""
                modified = model.get("modified_at")
                parsed_modified = _parse_list_model_time(modified)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid Ollama model at index {index}") from exc
            result.append(OllamaModelInfo(name, size, digest, parsed_modified))
        return result

    def delete_model(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        self._request_bytes(
            "DELETE", "/api/delete", {"model": "", "name": model_name},
            timeout=timeout,
            cancellation_event=cancellation_event,
        )

    @staticmethod
    def is_valid_model_name(name: str) -> bool:
        """Match Go's deliberately minimal nonempty/no-space validation."""
        return bool(name) and " " not in name

    def _list_model_payload(
        self, timeout: float | None, cancellation_event: Event | None
    ) -> list[Any]:
        raw = self._request_bytes(
            "GET", "/api/tags", timeout=timeout,
            cancellation_event=cancellation_event,
        )
        try:
            payload = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"failed to get model list: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError("Ollama model list must contain a models array")
        models = payload.get("models")
        if models is None:
            return []
        if not isinstance(models, list):
            raise ValueError("Ollama model list must contain a models array")
        for index, model in enumerate(models):
            try:
                _validate_list_model(model)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Ollama model at index {index} is invalid") from exc
        return models

    def _consume_progress(
        self,
        path: str,
        request: Mapping[str, Any],
        *,
        timeout: float | None,
        cancellation_event: Event | None,
        operation: str,
    ) -> None:
        connection, response = self._open(
            "POST", path, request, timeout=timeout,
            cancellation_event=cancellation_event,
        )
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_close_on_cancellation,
                args=(connection, cancellation_event, stop_watcher),
                daemon=True,
            )
            watcher.start()
        try:
            for raw_line in response:
                if not raw_line.strip():
                    continue
                try:
                    item = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(f"decode Ollama {operation} progress: {exc}") from exc
                if isinstance(item, dict) and item.get("error"):
                    raise RuntimeError(f"failed to {operation}: {item['error']}")
        except OSError as exc:
            if cancellation_event is not None and cancellation_event.is_set():
                raise OllamaRequestCancelled("Ollama request canceled") from exc
            raise
        finally:
            stop_watcher.set()
            response.close()
            connection.close()
            if watcher is not None:
                watcher.join()

    def _open(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ):
        url = self.base_url + path
        current_method = method.upper()
        current_body = body
        for redirect_count in range(MAX_REDIRECTS + 1):
            if cancellation_event is not None and cancellation_event.is_set():
                raise OllamaRequestCancelled("Ollama request canceled")
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                raise ValueError(f"invalid Ollama service URL: {url}")
            port = parsed.port or (443 if parsed.scheme == "https" else 80)
            connection_type = (
                http.client.HTTPSConnection
                if parsed.scheme == "https"
                else http.client.HTTPConnection
            )
            connection = connection_type(
                parsed.hostname, port, timeout=self.connect_timeout
            )
            request_path = parsed.path or "/"
            if parsed.query:
                request_path += "?" + parsed.query
            headers = {}
            encoded_body = None
            if current_body is not None:
                encoded_body = json.dumps(
                    current_body, separators=(",", ":"), ensure_ascii=False
                ).encode("utf-8")
                headers["Content-Type"] = "application/json"
            try:
                with _cancel_connection(connection, cancellation_event):
                    connection.connect()
                    if connection.sock is not None:
                        connection.sock.settimeout(timeout)
                    connection.request(
                        current_method, request_path, body=encoded_body, headers=headers
                    )
                    response = connection.getresponse()
            except Exception as exc:
                connection.close()
                if cancellation_event is not None and cancellation_event.is_set():
                    raise OllamaRequestCancelled("Ollama request canceled") from exc
                raise

            if response.status in (301, 302, 303, 307, 308) and response.getheader(
                "Location"
            ):
                status = response.status
                if redirect_count >= MAX_REDIRECTS:
                    response.close()
                    connection.close()
                    raise ValueError(f"stopped after {MAX_REDIRECTS} Ollama redirects")
                next_url = urljoin(url, response.getheader("Location"))
                response.close()
                connection.close()
                if status == 303 or (
                    status in (301, 302) and current_method not in ("GET", "HEAD")
                ):
                    current_method = "GET"
                    current_body = None
                url = next_url
                continue

            if response.status < 200 or response.status >= 300:
                status = response.status
                message = response.read(1 << 20).decode("utf-8", errors="replace")
                response.close()
                connection.close()
                raise OllamaHTTPError(status, message)
            return connection, response
        raise AssertionError("redirect loop exited without returning or raising")

    def _request_bytes(
        self,
        method: str,
        path: str,
        body=None,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> bytes:
        if cancellation_event is not None and cancellation_event.is_set():
            raise OllamaRequestCancelled("Ollama request canceled")
        connection, response = self._open(
            method,
            path,
            body,
            timeout=timeout,
            cancellation_event=cancellation_event,
        )
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_close_on_cancellation,
                args=(connection, cancellation_event, stop_watcher),
                daemon=True,
            )
            watcher.start()
        try:
            return response.read()
        except OSError as exc:
            if cancellation_event is not None and cancellation_event.is_set():
                raise OllamaRequestCancelled("Ollama request canceled") from exc
            raise
        finally:
            stop_watcher.set()
            response.close()
            connection.close()
            if watcher is not None:
                watcher.join()

    def start_service(
        self,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        with self._availability_lock:
            try:
                self._request_bytes(
                    "HEAD", "/", timeout=timeout, cancellation_event=cancellation_event
                )
            except OllamaRequestCancelled:
                raise
            except Exception as exc:
                self._available = False
                if self.optional:
                    return
                raise RuntimeError(f"Ollama service unavailable: {exc}") from exc
            self._available = True

    def is_model_available(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> bool:
        self.start_service(timeout=timeout, cancellation_event=cancellation_event)
        if not self.is_available and self.optional:
            return False
        try:
            payload = json.loads(
                self._request_bytes(
                    "GET",
                    "/api/tags",
                    timeout=timeout,
                    cancellation_event=cancellation_event,
                )
            )
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
            raise RuntimeError(f"failed to get model list: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(
            payload.get("models", []), list
        ):
            raise ValueError("Ollama model list must contain a models array")
        expected = model_name if ":" in model_name else model_name + ":latest"
        return any(
            isinstance(model, dict) and model.get("name") == expected
            for model in payload.get("models", [])
        )

    def pull_model(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.start_service(timeout=timeout, cancellation_event=cancellation_event)
        if not self.is_available and self.optional:
            return
        if self.is_model_available(
            model_name, timeout=timeout, cancellation_event=cancellation_event
        ):
            return
        connection, response = self._open(
            "POST",
            "/api/pull",
            {"name": model_name, "stream": True},
            timeout=timeout,
            cancellation_event=cancellation_event,
        )
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_close_on_cancellation,
                args=(connection, cancellation_event, stop_watcher),
                daemon=True,
            )
            watcher.start()
        try:
            for raw_line in response:
                if not raw_line.strip():
                    continue
                try:
                    progress = json.loads(raw_line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(f"decode Ollama pull progress: {exc}") from exc
                if isinstance(progress, dict) and progress.get("error"):
                    raise RuntimeError(f"failed to pull model: {progress['error']}")
                if isinstance(progress, dict) and progress_callback is not None:
                    progress_callback(progress)
        except OSError as exc:
            if cancellation_event is not None and cancellation_event.is_set():
                raise OllamaRequestCancelled("Ollama request canceled") from exc
            raise
        finally:
            stop_watcher.set()
            response.close()
            connection.close()
            if watcher is not None:
                watcher.join()

    def ensure_model_available(
        self,
        model_name: str,
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> None:
        if cancellation_event is not None and cancellation_event.is_set():
            raise OllamaRequestCancelled("Ollama request canceled")
        if not self.is_available and self.optional:
            return
        try:
            available = self.is_model_available(
                model_name, timeout=timeout, cancellation_event=cancellation_event
            )
        except OllamaRequestCancelled:
            raise
        except Exception:
            if self.optional:
                return
            raise
        if not available:
            self.pull_model(
                model_name,
                timeout=timeout,
                cancellation_event=cancellation_event,
            )

    def chat(
        self,
        request: Mapping[str, Any],
        *,
        stream: bool,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield chat response objects and reject successful-looking EOF."""
        self.start_service(timeout=timeout, cancellation_event=cancellation_event)
        connection, response = self._open(
            "POST", "/api/chat", request, timeout=timeout,
            cancellation_event=cancellation_event,
        )
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_close_on_cancellation,
                args=(connection, cancellation_event, stop_watcher),
                daemon=True,
            )
            watcher.start()
        completed = False
        try:
            if stream:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    item = _decode_response(raw_line)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"]))
                    completed = completed or item.get("done") is True
                    yield item
            else:
                raw = response.read()
                if raw.strip():
                    item = _decode_response(raw)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"]))
                    completed = item.get("done") is True
                    yield item
            if not completed:
                raise EOFError("Ollama chat ended before done (unexpected EOF)")
        finally:
            stop_watcher.set()
            response.close()
            connection.close()
            if watcher is not None:
                watcher.join()

    def generate(
        self,
        request: Mapping[str, Any],
        *,
        stream: bool | None = None,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield raw ``/api/generate`` responses like Go's Generate callback.

        A missing stream flag uses Ollama's streaming default. Unlike chat,
        the Go Generate wrapper accepts EOF without a final ``done`` response;
        this adapter preserves that behavior.
        """
        self.start_service(timeout=timeout, cancellation_event=cancellation_event)
        should_stream = stream
        if should_stream is None:
            should_stream = request.get("stream") is not False
        connection, response = self._open(
            "POST", "/api/generate", request, timeout=timeout,
            cancellation_event=cancellation_event,
        )
        stop_watcher = Event()
        watcher = None
        if cancellation_event is not None:
            watcher = Thread(
                target=_close_on_cancellation,
                args=(connection, cancellation_event, stop_watcher),
                daemon=True,
            )
            watcher.start()
        try:
            if should_stream:
                for raw_line in response:
                    if not raw_line.strip():
                        continue
                    item = _decode_response(raw_line)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"]))
                    yield item
            else:
                raw = response.read()
                if raw.strip():
                    item = _decode_response(raw)
                    if item.get("error"):
                        raise RuntimeError(str(item["error"]))
                    yield item
        except OSError as exc:
            if cancellation_event is not None and cancellation_event.is_set():
                raise OllamaRequestCancelled("Ollama request canceled") from exc
            raise
        finally:
            stop_watcher.set()
            response.close()
            connection.close()
            if watcher is not None:
                watcher.join()

    def embeddings(
        self,
        request: Mapping[str, Any],
        *,
        timeout: float | None = None,
        cancellation_event: Event | None = None,
    ) -> dict[str, Any]:
        """Call Ollama's non-streaming ``/api/embed`` endpoint."""
        self.start_service(timeout=timeout, cancellation_event=cancellation_event)
        raw = self._request_bytes(
            "POST",
            "/api/embed",
            request,
            timeout=timeout,
            cancellation_event=cancellation_event,
        )
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"decode Ollama embeddings response: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError("Ollama embeddings response must be an object")
        return value


def _decode_response(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"decode Ollama chat response: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("Ollama chat response must be an object")
    return value


def _validate_list_model(model: Any) -> None:
    """Validate the fields decoded by Ollama Go API's ListModelResponse."""
    if not isinstance(model, dict):
        raise TypeError("Ollama model must be an object")
    for field in ("name", "model", "remote_model", "remote_host", "digest"):
        value = model.get(field)
        if value is not None and not isinstance(value, str):
            raise TypeError(f"Ollama model {field} must be a string")
    size = model.get("size")
    if size is not None and (
        type(size) is not int or not -(1 << 63) <= size < (1 << 63)
    ):
        raise TypeError("Ollama model size must be a 64-bit integer")
    modified = model.get("modified_at")
    if modified is not None:
        _parse_list_model_time(modified)
    details = model.get("details")
    if details is not None:
        if not isinstance(details, dict):
            raise TypeError("Ollama model details must be an object")
        for field in (
            "parent_model",
            "format",
            "family",
            "parameter_size",
            "quantization_level",
        ):
            value = details.get(field)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"Ollama model details {field} must be a string")
        families = details.get("families")
        if families is not None and (
            not isinstance(families, list)
            or any(not isinstance(family, str) for family in families)
        ):
            raise TypeError("Ollama model detail families must be strings")


def _parse_list_model_time(value: Any) -> datetime:
    """Parse the RFC3339 timestamp accepted by Go's ``time.Time`` decoder."""
    if value is None:
        return datetime.min.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        raise TypeError("Ollama model modified_at must be a string")
    match = _RFC3339_PATTERN.fullmatch(value)
    if match is None:
        raise ValueError("Ollama model modified_at must be an RFC3339 timestamp")
    timestamp, fraction, zone = match.groups()
    if zone == "Z":
        zone = "+00:00"
    return datetime.fromisoformat(timestamp + (fraction or "")[:6] + zone)


def _close_on_cancellation(connection, cancellation_event: Event, stop: Event) -> None:
    while not stop.is_set():
        if cancellation_event.wait(0.01):
            connection.close()
            return


@contextmanager
def _cancel_connection(connection, cancellation_event: Event | None):
    stop = Event()
    watcher = None
    if cancellation_event is not None:
        watcher = Thread(
            target=_close_on_cancellation,
            args=(connection, cancellation_event, stop),
            daemon=True,
        )
        watcher.start()
    try:
        yield
    finally:
        stop.set()
        if watcher is not None:
            watcher.join()
