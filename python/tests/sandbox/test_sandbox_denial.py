from __future__ import annotations

import pytest

from rag_agentic.sandbox.denial import (
    DenialReason,
    ExitStatus,
    classify_denial,
    classify_run_denial,
    looks_like_network_denial,
)
from rag_agentic.sandbox.policy import NetworkMode, Policy


def test_classifies_error_path_and_bounds_snippet() -> None:
    denial = classify_denial(
        ExitStatus(1),
        "",
        "touch: /workspace/blocked.txt: Permission denied\n" + ("x" * 700),
    )
    assert denial.reason is DenialReason.PERMISSION_DENIED
    assert denial.path == "/workspace/blocked.txt"
    assert len(denial.snippet.encode("utf-8")) <= 512


@pytest.mark.parametrize("status", [ExitStatus(0), ExitStatus(1, killed=True), ExitStatus(127), ExitStatus(2)])
def test_ignores_success_killed_and_shell_misuse(status) -> None:
    assert classify_denial(status, "", "operation not permitted").reason is DenialReason.NONE


def test_sandbox_marker_without_path_is_still_a_denial() -> None:
    result = classify_denial(ExitStatus(1), "", "sandbox violation")
    assert result.reason is DenialReason.POLICY
    assert result.path == ""


def test_network_failure_only_classifies_when_network_is_denied() -> None:
    status = ExitStatus(7)
    assert looks_like_network_denial(status, "", "Could not resolve host: example.test")
    denied = classify_run_denial(Policy(network=NetworkMode.DENIED), status, "", "connection refused")
    unrestricted = classify_run_denial(Policy(network=NetworkMode.UNRESTRICTED), status, "", "connection refused")
    assert denied.reason is DenialReason.POLICY
    assert unrestricted.reason is DenialReason.NONE


def test_exit_zero_does_not_report_earlier_failed_command_as_denial() -> None:
    assert classify_denial(ExitStatus(0), "permission denied", "").reason is DenialReason.NONE
