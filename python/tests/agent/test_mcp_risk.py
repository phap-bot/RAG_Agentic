import unittest

from rag_agentic.agent.mcp_risk import (
    MCPApprovalPolicy,
    MCPTool,
    MCPToolAnnotations,
    MCPToolPolicy,
    declared_risk,
    pending_downgrade,
    tool_risk,
)
from rag_agentic.agent.policy import ACCESS_AUTO_WRITE, ACCESS_CONFIRM, ACCESS_READ_ONLY, decide, Rules, Verdict


class StubChecker:
    def __init__(self, row=None, error=None):
        self.row = row
        self.error = error
        self.observed = []
        self.enabled = True

    def is_required(self, *_args):
        if self.error:
            raise self.error
        return False

    def is_enabled(self, *_args):
        return self.enabled

    def policy(self, *_args):
        if self.error:
            raise self.error
        return self.row

    def observe_risk(self, _tenant, _service, _tool, risk):
        self.observed.append(risk)


class MCPRiskTests(unittest.TestCase):
    def test_only_positive_read_only_hint_lowers_default_write_risk(self):
        self.assertEqual("read", declared_risk(MCPTool("read", MCPToolAnnotations(read_only_hint=True))))
        self.assertEqual("write", declared_risk(MCPTool("write", MCPToolAnnotations(read_only_hint=False, destructive_hint=True))))
        self.assertEqual("write", declared_risk(MCPTool("unknown")))
        self.assertEqual("write", declared_risk(None))

    def test_workspace_risk_override_and_pending_downgrade(self):
        raised = MCPToolPolicy(observed_risk="write")
        self.assertEqual("write", tool_risk(raised, "read"))
        self.assertTrue(pending_downgrade(raised, "read"))
        self.assertEqual("read", tool_risk(MCPToolPolicy(risk="read", observed_risk="write"), "write"))
        self.assertFalse(pending_downgrade(MCPToolPolicy(risk="read", observed_risk="write"), "read"))

    def test_action_tracks_only_raised_observed_risk_and_access(self):
        checker = StubChecker()
        policy = MCPApprovalPolicy(checker)
        read = MCPTool("read", MCPToolAnnotations(read_only_hint=True))
        write = MCPTool("write")
        action = policy.action(1, "svc", read)
        self.assertEqual(["read"], checker.observed)
        self.assertEqual(Verdict.ALLOW, decide(action, Rules(ACCESS_READ_ONLY)))
        self.assertEqual(Verdict.ASK, decide(policy.action(1, "svc", write), Rules(ACCESS_CONFIRM)))
        self.assertEqual(Verdict.ALLOW, decide(policy.action(1, "svc", write), Rules(ACCESS_AUTO_WRITE)))
        checker.row = MCPToolPolicy(observed_risk="write")
        checker.observed.clear()
        self.assertEqual(Verdict.ASK, decide(policy.action(1, "svc", read), Rules(ACCESS_CONFIRM)))
        self.assertEqual([], checker.observed)

    def test_required_policy_and_fail_closed_reads(self):
        checker = StubChecker(MCPToolPolicy(require_approval=True))
        policy = MCPApprovalPolicy(checker)
        action = policy.action(1, "svc", MCPTool("read", MCPToolAnnotations(read_only_hint=True)))
        self.assertEqual(Verdict.ASK, decide(action, Rules(ACCESS_AUTO_WRITE)))
        failed = MCPApprovalPolicy(StubChecker(error=OSError("db unavailable")), fail_close=True)
        self.assertEqual(Verdict.ASK, decide(failed.action(1, "svc", MCPTool("write")), Rules(ACCESS_AUTO_WRITE)))
        fail_open = MCPApprovalPolicy(StubChecker(error=OSError("db unavailable")), fail_close=False)
        self.assertEqual(Verdict.ALLOW, decide(fail_open.action(1, "svc", MCPTool("write")), Rules(ACCESS_AUTO_WRITE)))

    def test_identity_and_bulk_policy_filtering(self):
        checker = StubChecker()
        checker.list_by_service = lambda *_: [
            MCPToolPolicy(tenant_id=1, service_id="svc", tool_name="read", risk="probe"),
            MCPToolPolicy(tenant_id=2, service_id="svc", tool_name="read", risk="destructive"),
        ]
        policy = MCPApprovalPolicy(checker)
        self.assertFalse(policy.is_enabled(0, "svc", "tool"))
        self.assertTrue(policy.is_enabled(1, "svc", "tool"))
        risks = policy.tool_risks(1, "svc", [MCPTool("read", MCPToolAnnotations(read_only_hint=True)), None])
        self.assertEqual({"read": "probe"}, risks)


if __name__ == "__main__":
    unittest.main()
