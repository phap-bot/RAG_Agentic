"""Private per-request LLM debug records.

Adapted from Tencent/WeKnora ``internal/logger/llm_logger.go`` and
``internal/models/chat/llm_debug.go``; see the repository LICENSE.
Debug records contain complete prompts and model outputs, so this logger only
activates when ``LLM_DEBUG_LOG`` is explicitly enabled and uses private file
permissions where the platform supports POSIX modes.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Iterator, Mapping


_request_id: ContextVar[str] = ContextVar("rag_agentic_llm_debug_request_id", default="")
_MAX_FILENAME_ID = 128
_DEBUG_RETENTION_SECONDS = 7 * 24 * 60 * 60


@dataclass
class LLMToolCallInfo:
    id: str = ""
    func_name: str = ""
    arguments: str = ""


@dataclass
class LLMMessage:
    role: str = ""
    content: str = ""
    name: str = ""
    tool_call_id: str = ""
    images: list[str] = field(default_factory=list)
    tool_calls: list[LLMToolCallInfo] = field(default_factory=list)


@dataclass
class RecordSection:
    title: str
    content: str


@dataclass
class LLMCallRecord:
    call_type: str
    model: str
    duration_seconds: float = 0.0
    sections: list[RecordSection] = field(default_factory=list)
    error: str = ""


@contextmanager
def request_id_context(request_id: str) -> Iterator[None]:
    """Attach a request ID to all debug records emitted in this context."""
    token = _request_id.set(request_id)
    try:
        yield
    finally:
        _request_id.reset(token)


def truncate_runes(value: str, max_runes: int) -> str:
    if len(value) <= max_runes:
        return value
    return value[:max_runes] + "..."


def format_messages(messages: list[LLMMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        header = f"[{message.role}]"
        if message.name:
            header += f" name={message.name}"
        if message.tool_call_id:
            header += f" tool_call_id={message.tool_call_id}"
        parts.append(header + "\n")
        if message.content:
            parts.append(message.content + "\n")
        for image in message.images:
            if len(image) > 80:
                parts.append(
                    f"[image: {truncate_runes(image, 80)} ({len(image.encode('utf-8'))} bytes)]\n"
                )
            else:
                parts.append(f"[image: {image}]\n")
        for call in message.tool_calls:
            parts.append(
                f"  -> tool_call: id={call.id}, func={call.func_name}, "
                f"args={call.arguments}\n"
            )
        parts.append("\n")
    return "".join(parts)


def format_tool_calls(calls: list[LLMToolCallInfo]) -> str:
    return "".join(
        f"[tool_call] id={call.id}, func={call.func_name}\n{call.arguments}\n\n"
        for call in calls
    )


def build_debug_filename(request_id: str, *, now: datetime | None = None) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "_", request_id)[:_MAX_FILENAME_ID]
    if safe.strip("_"):
        return safe + ".log"
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S.%f")[:-3]
    return timestamp + ".log"


def _duration_string(duration_seconds: float) -> str:
    milliseconds = max(0, int(duration_seconds * 1000 + 0.5))
    if milliseconds == 0:
        return "0s"
    seconds, millis = divmod(milliseconds, 1000)
    if seconds == 0:
        return f"{millis}ms"
    if seconds < 60:
        fraction = f".{millis:03d}".rstrip("0") if millis else ""
        return f"{seconds}{fraction}s"
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours}h")
    if minutes or hours:
        parts.append(f"{minutes}m")
    parts.append(f"{seconds}{f'.{millis:03d}'.rstrip('0') if millis else ''}s")
    return "".join(parts)


def format_record(record: LLMCallRecord, *, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now().astimezone()).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    separator = f"================ {record.call_type} ================"
    parts = ["\n", separator, "\n", f"Time:     {timestamp}\n", f"Model:    {record.model}\n"]
    if record.duration_seconds > 0:
        parts.append(f"Duration: {_duration_string(record.duration_seconds)}\n")
    for section in record.sections:
        parts.extend((f"\n---------- {section.title} ----------\n", section.content))
        if not section.content.endswith("\n"):
            parts.append("\n")
    if record.error:
        parts.extend(("\n---------- Error ----------\n", record.error, "\n"))
    parts.extend(("=" * len(separator), "\n"))
    return "".join(parts)


class LLMDebugLogger:
    def __init__(self, directory: str | os.PathLike[str] | None = None):
        self.directory = Path(directory) if directory is not None else None
        self._lock = threading.Lock()
        self.enabled = False
        if self.directory is None:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        except OSError as exc:
            print(f"llm_debug: failed to create dir {self.directory}: {exc}", file=sys.stderr)
            return
        self.enabled = True
        self.cleanup_old_files()

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None):
        env = os.environ if environ is None else environ
        value = env.get("LLM_DEBUG_LOG", "").strip()
        if value in ("", "false", "0"):
            return cls()
        if value not in ("true", "1"):
            return cls(value)

        log_path = env.get("LOG_PATH", "").strip()
        if log_path:
            directory = Path(log_path).parent / "llm_debug"
        else:
            executable = sys.executable
            marker = ".app/Contents/MacOS"
            if marker in executable:
                app_path = executable[: executable.index(marker) + len(".app")]
                app_name = Path(app_path).stem or "WeKnora Lite"
                directory = Path.home() / "Library" / "Logs" / app_name / app_name
            else:
                directory = Path("llm_debug")
        return cls(directory)

    def cleanup_old_files(self, *, now: float | None = None) -> None:
        if not self.enabled or self.directory is None:
            return
        cutoff = (time.time() if now is None else now) - _DEBUG_RETENTION_SECONDS
        try:
            entries = tuple(self.directory.iterdir())
        except OSError:
            return
        for entry in entries:
            try:
                if entry.is_dir():
                    continue
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()
            except OSError:
                continue

    def log(self, record: LLMCallRecord, *, request_id: str | None = None) -> Path | None:
        if not self.enabled or self.directory is None:
            return None
        filename = build_debug_filename(
            _request_id.get() if request_id is None else request_id
        )
        path = self.directory / filename
        data = format_record(record).encode("utf-8")
        try:
            with self._lock:
                descriptor = os.open(
                    path,
                    os.O_CREAT | os.O_APPEND | os.O_WRONLY,
                    0o600,
                )
                with os.fdopen(descriptor, "ab") as output:
                    output.write(data)
        except OSError as exc:
            print(f"llm_debug: open {path}: {exc}", file=sys.stderr)
            return None
        return path
