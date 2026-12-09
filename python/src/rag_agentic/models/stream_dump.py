"""Opt-in JSONL dumps of raw LLM streaming requests and provider packets."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _dump_directory() -> Path | None:
    configured = os.getenv("WEKNORA_LLM_STREAM_RAW_DUMP_DIR", "").strip()
    if configured:
        return Path(configured).expanduser()
    enabled = os.getenv("WEKNORA_LLM_STREAM_RAW_DUMP", "").strip().lower()
    if enabled in {"1", "true", "yes"}:
        return Path.home() / ".weknora" / "investigate" / "llm-stream"
    return None


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class StreamPacketDumper:
    """Append one opt-in stream session as JSONL, silently disabling on I/O errors."""

    def __init__(self, model: str, request: Any) -> None:
        self.model = model
        self.path: Path | None = None
        self._file = None
        self._sequence = 0
        directory = _dump_directory()
        if directory is None:
            return
        try:
            directory.mkdir(parents=True, exist_ok=True)
            safe_model = re.sub(r"[^a-zA-Z0-9_-]", "_", model) or "model"
            filename = f"llm_stream_{safe_model}_{time.time_ns()}.jsonl"
            path = (directory / filename).resolve()
            if path.parent != directory.resolve():
                return
            self._file = path.open("a", encoding="utf-8", newline="\n")
            self.path = path
            self._write({"type": "request", "model": model, "timestamp": _timestamp(), "data": request})
        except (OSError, TypeError, ValueError):
            self.close()

    def _write(self, record: dict[str, Any]) -> None:
        if self._file is None:
            return
        try:
            self._file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._file.flush()
        except (OSError, TypeError, ValueError):
            self.close()

    def write_packet_raw(self, raw: bytes) -> None:
        if self._file is None or not raw:
            return
        trimmed = raw.strip()
        if not trimmed:
            return
        self._sequence += 1
        try:
            text = trimmed.decode("utf-8")
            json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._write({"type": "packet", "seq": self._sequence, "timestamp": _timestamp(), "data_raw": trimmed.decode("utf-8", errors="replace")})
            return
        if self._file is not None:
            try:
                self._file.write(text + "\n")
                self._file.flush()
            except OSError:
                self.close()

    def write_error(self, message: str) -> None:
        if message.strip():
            self._write({"type": "error", "model": self.model, "timestamp": _timestamp(), "message": message})

    def close(self) -> None:
        file, self._file = self._file, None
        if file is not None:
            try:
                file.close()
            except OSError:
                pass
