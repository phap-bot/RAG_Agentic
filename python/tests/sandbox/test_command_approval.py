import asyncio

import pytest

from rag_agentic.sandbox.command_approval import (
    CommandApproval,
    CommandApprovalDecision,
    CommandApprovalRequest,
    FileChange,
    ScriptFact,
    TargetFact,
    command_approval_scope,
    current_command_approval,
)


def test_command_approval_scope_binds_and_restores_nested_calls():
    assert current_command_approval() is None
    outer = CommandApproval(tool="shell_exec", command="echo outer")
    inner = CommandApproval(tool="write_sandbox_file", command="write inner")

    with command_approval_scope(outer):
        assert current_command_approval() is outer
        with command_approval_scope(inner):
            assert current_command_approval() is inner
        assert current_command_approval() is outer

    assert current_command_approval() is None


def test_command_approval_context_is_isolated_between_async_tool_calls():
    async def run_call(command):
        approval = CommandApproval(tool="shell_exec", command=command)
        with command_approval_scope(approval):
            await asyncio.sleep(0)
            return current_command_approval().command

    async def run_calls():
        return await asyncio.gather(run_call("first"), run_call("second"))

    assert asyncio.run(run_calls()) == ["first", "second"]
    assert current_command_approval() is None


def test_request_contract_keeps_default_safe_evidence_and_decision_shape():
    request = CommandApprovalRequest()
    assert request.targets_complete is False
    assert request.scripts_incomplete is False
    assert request.targets == ()
    assert request.scripts == ()
    assert CommandApprovalDecision() == CommandApprovalDecision(
        approved=False,
        session=False,
        access="",
        reason="",
        risk_level="",
    )

    assert TargetFact(path="/tmp/a", type="file").to_wire() == {"path": "/tmp/a", "type": "file"}
    assert TargetFact(path="/tmp", type="directory", size=10, entries=2).to_wire() == {
        "path": "/tmp", "type": "directory", "size": 10, "entries": 2,
    }
    assert ScriptFact(path="run.py", content="print(1)").to_wire() == {
        "path": "run.py", "content": "print(1)",
    }


def test_file_change_contract_describes_mutation_without_running_it():
    called = False

    def apply(current: bytes, exists: bool) -> bytes:
        nonlocal called
        called = True
        return (current if exists else b"") + b"new"

    change = FileChange(path="/workspace/out", mode="append", apply=apply, preview="new")

    assert change.path == "/workspace/out"
    assert change.mode == "append"
    assert change.preview == "new"
    assert not called
    assert change.apply(b"old", True) == b"oldnew"
    assert called


def test_context_scope_rejects_untyped_approval_binding():
    with pytest.raises(TypeError, match="CommandApproval"):
        with command_approval_scope(object()):
            pass
