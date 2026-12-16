"""Classify likely sandbox denials from a completed process result.

Port of ``internal/localsandbox/core/denial.go``. Adapted from Tencent/WeKnora
(MIT): https://github.com/Tencent/WeKnora/blob/main/internal/localsandbox/core/denial.go
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import re

from rag_agentic.sandbox.policy import NetworkMode, Policy


class DenialReason(IntEnum):
    NONE = 0
    OPERATION_NOT_PERMITTED = 1
    PERMISSION_DENIED = 2
    READ_ONLY_FILESYSTEM = 3
    POLICY = 4


@dataclass(frozen=True)
class ExitStatus:
    code: int
    killed: bool = False
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class Denial:
    reason: DenialReason = DenialReason.NONE
    path: str = ""
    snippet: str = ""

    def is_denied(self) -> bool:
        return self.reason is not DenialReason.NONE


_MARKERS = (
    ("operation not permitted", DenialReason.OPERATION_NOT_PERMITTED),
    ("permission denied", DenialReason.PERMISSION_DENIED),
    ("read-only file system", DenialReason.READ_ONLY_FILESYSTEM),
    ("sandbox", DenialReason.POLICY),
)
_NETWORK_MARKERS = (
    "could not resolve host", "couldn't connect to server", "could not connect to server",
    "connection refused", "network is unreachable",
)
_DENIAL_PATH = re.compile(
    r"(?i)((?:/|\./|\.\./)[^\s:]*(?:[^\s:]|\\ )*)"
    r"\s*:\s*(?:operation not permitted|permission denied|read-only file system)"
)
_SNIPPET_LIMIT = 512
_IGNORED_EXIT_CODES = {2, 126, 127}


def classify_denial(status: ExitStatus, stdout: str, stderr: str) -> Denial:
    if status.killed or status.code == 0 or status.code in _IGNORED_EXIT_CODES:
        return Denial()
    combined = stderr + "\n" + stdout
    match = _DENIAL_PATH.search(combined)
    path = match.group(1).strip() if match else ""
    lowered = combined.lower()
    for marker, reason in _MARKERS:
        if marker in lowered:
            return Denial(reason, path, _truncate_snippet(combined))
    return Denial()


def looks_like_network_denial(status: ExitStatus, stdout: str, stderr: str) -> bool:
    if status.killed or status.code == 0 or status.code in _IGNORED_EXIT_CODES:
        return False
    lowered = (stderr + "\n" + stdout).lower()
    return any(marker in lowered for marker in _NETWORK_MARKERS)


def classify_run_denial(policy: Policy, status: ExitStatus, stdout: str, stderr: str) -> Denial:
    denial = classify_denial(status, stdout, stderr)
    if denial.is_denied():
        return denial
    if policy.network is NetworkMode.DENIED and looks_like_network_denial(status, stdout, stderr):
        return Denial(DenialReason.POLICY, snippet=_truncate_snippet(stderr + "\n" + stdout))
    return Denial()


def _truncate_snippet(output: str) -> str:
    trimmed = output.strip()
    encoded = trimmed.encode("utf-8")
    if len(encoded) <= _SNIPPET_LIMIT:
        return trimmed
    # Go slices by bytes; decode with replacement to preserve the bounded size
    # without raising if the cut falls in the middle of a UTF-8 code point.
    return encoded[-_SNIPPET_LIMIT:].decode("utf-8", errors="replace")
