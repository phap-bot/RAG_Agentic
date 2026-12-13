import unittest

from rag_agentic.agent.policy import (
    ACCESS_AUTO_WRITE,
    ACCESS_CONFIRM,
    ACCESS_READ_ONLY,
    RISK_DESTRUCTIVE,
    RISK_PROBE,
    RISK_READ,
    RISK_WRITE,
    Action,
    Rules,
    Verdict,
    covers,
    decide,
    grantable,
    offered,
    pregrantable,
    risk_above,
)


class AgentPolicyTests(unittest.TestCase):
    def test_read_only_hides_mutations_but_keeps_reads_and_probes(self):
        self.assertTrue(offered(ACCESS_READ_ONLY, RISK_READ))
        self.assertTrue(offered(ACCESS_READ_ONLY, RISK_PROBE))
        self.assertFalse(offered(ACCESS_READ_ONLY, RISK_WRITE))
        self.assertFalse(offered(ACCESS_READ_ONLY, RISK_DESTRUCTIVE))
        self.assertEqual(Verdict.DENY, decide(Action(RISK_WRITE), Rules(ACCESS_READ_ONLY)))

    def test_verdicts_preserve_access_and_always_approval_rules(self):
        self.assertEqual(Verdict.ALLOW, decide(Action(RISK_READ), Rules(ACCESS_CONFIRM)))
        self.assertEqual(Verdict.ALLOW, decide(Action(RISK_PROBE), Rules(ACCESS_CONFIRM)))
        self.assertEqual(Verdict.ASK, decide(Action(RISK_WRITE), Rules(ACCESS_CONFIRM)))
        self.assertEqual(Verdict.ALLOW, decide(Action(RISK_WRITE), Rules(ACCESS_AUTO_WRITE)))
        self.assertEqual(Verdict.ASK, decide(Action(RISK_WRITE, always=True), Rules(ACCESS_AUTO_WRITE)))
        self.assertEqual(Verdict.ASK, decide(Action(RISK_DESTRUCTIVE), Rules(ACCESS_AUTO_WRITE)))
        self.assertEqual(Verdict.ASK, decide(Action("future-risk"), Rules(ACCESS_AUTO_WRITE)))

    def test_grants_only_cover_allowed_risks_and_grantable_actions(self):
        self.assertTrue(grantable(Action(RISK_WRITE)))
        self.assertFalse(grantable(Action(RISK_DESTRUCTIVE)))
        self.assertFalse(grantable(Action(RISK_WRITE, always=True)))
        self.assertTrue(pregrantable(Action(RISK_DESTRUCTIVE)))
        self.assertFalse(pregrantable(Action(RISK_DESTRUCTIVE, always=True)))
        self.assertTrue(covers(RISK_DESTRUCTIVE, RISK_WRITE))
        self.assertFalse(covers(RISK_WRITE, RISK_DESTRUCTIVE))
        self.assertFalse(covers("unknown", RISK_READ))
        self.assertFalse(risk_above("unknown", RISK_READ))


if __name__ == "__main__":
    unittest.main()
