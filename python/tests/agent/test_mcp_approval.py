from rag_agentic.agent.approval_gate import ApprovalDecision
from rag_agentic.agent.mcp_approval import (
    ApprovalGateMCPAuthorizer,
    MCPApprovalContext,
)
from rag_agentic.agent.mcp_catalog import (
    MCPDirectoryTool,
    MCPRequestScope,
    MCPService,
    MCPToolDefinition,
)
from rag_agentic.agent.mcp_risk import MCPToolAnnotations
from rag_agentic.agent.policy import Verdict
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent_prompt import AgentPrompt, PromptSuspension, PROMPT_ANSWERED, PROMPT_KIND_TOOL_APPROVAL


class _Gate:
    def __init__(self, verdict, decision=None):
        self.result = verdict
        self.decision = decision or ApprovalDecision()
        self.requests = []
        self.resumed = []
        self.executed = []

    def verdict(self, *_args):
        return self.result

    def request_and_wait(self, request):
        self.requests.append(request)
        return self.decision

    def resume_decision(self, prompt, emit):
        self.resumed.append((prompt, emit))
        return self.decision

    def mark_executed(self, pending_id):
        self.executed.append(pending_id)


def _target():
    return MCPDirectoryTool(
        MCPService(id="orders", name="Orders"),
        MCPToolDefinition(
            name="update_order",
            description="Update order status",
            input_schema={"type": "object"},
            annotations=MCPToolAnnotations(read_only_hint=False),
        ),
    )


def test_allowed_policy_write_does_not_create_prompt():
    gate = _Gate(Verdict.ALLOW)
    authorizer = ApprovalGateMCPAuthorizer(MCPApprovalContext(gate=gate, emit=None))

    decision = authorizer.authorize(
        MCPRequestScope(tenant_id=4, principal="user-4", access_level="auto_write"),
        _target(), {"status": "paid"}, ToolCallContext("call-1", 0),
    )

    assert decision.approved
    assert gate.requests == []


def test_approval_request_contains_bound_identity_and_cancellation_scope():
    gate = _Gate(Verdict.ASK, ApprovalDecision(approved=True, pending_id="pending-9"))
    emitted = []
    snapshot = b"run-state"
    call_context = ToolCallContext(
        "call-2", 1, session_id="session-3", message_id="message-4",
        snapshot_bytes=snapshot,
    )
    scope = MCPRequestScope(tenant_id=4, principal="user-4", access_level="confirm")
    authorizer = ApprovalGateMCPAuthorizer(MCPApprovalContext(
        gate=gate, emit=emitted.append, assistant_message_id="assistant-5", request_id="request-6",
    ))

    decision = authorizer.authorize(scope, _target(), {"status": "paid"}, call_context)

    assert decision.approved
    assert decision.pending_id == "pending-9"
    request = gate.requests[0]
    assert (request.tenant_id, request.user_id) == (4, "user-4")
    assert (request.session_id, request.assistant_message_id, request.request_id) == (
        "session-3", "assistant-5", "request-6",
    )
    assert request.args == {"status": "paid"}
    assert request.snapshot == snapshot
    assert request.snapshot_version > 0
    assert request.tool_call_id == "call-2"

    authorizer.mark_executed(decision.pending_id)
    assert gate.executed == ["pending-9"]


def test_denied_and_suspended_approvals_never_authorize_execution():
    denied = ApprovalGateMCPAuthorizer(MCPApprovalContext(
        gate=_Gate(Verdict.DENY), emit=None,
    )).authorize(
        MCPRequestScope(tenant_id=4, principal="user-4", access_level="read_only"),
        _target(), {}, ToolCallContext("call-3", 0),
    )
    assert not denied.approved
    assert "access level" in denied.reason

    suspension = PromptSuspension(prompt_id="prompt-7", kind="tool_approval")
    gate = _Gate(Verdict.ASK, ApprovalDecision(suspended=suspension))
    waiting = ApprovalGateMCPAuthorizer(MCPApprovalContext(gate=gate, emit=lambda _event: None)).authorize(
        MCPRequestScope(tenant_id=4, principal="user-4", access_level="confirm"),
        _target(), {}, ToolCallContext("call-4", 0),
    )
    assert not waiting.approved
    assert waiting.suspend is suspension


def test_answered_parent_approval_is_recognized_for_its_original_resume_path():
    prompt = AgentPrompt(
        id="prompt-1", tenant_id=4, user_id="user-4", session_id="session-3",
        assistant_message_id="message-4", tool_call_id="call-2",
        kind=PROMPT_KIND_TOOL_APPROVAL, status=PROMPT_ANSWERED,
    )
    authorizer = ApprovalGateMCPAuthorizer(MCPApprovalContext(
        gate=_Gate(Verdict.ASK), emit=None, answered_prompt=prompt,
    ))
    scope = MCPRequestScope(tenant_id=4, principal="user-4")
    context = ToolCallContext("call-2", 1, session_id="session-3", message_id="message-4")

    assert authorizer.is_resuming(scope, _target(), context)
    assert not authorizer.is_resuming(scope, _target(), ToolCallContext(
        "other-call", 1, session_id="session-3", message_id="message-4",
    ))
