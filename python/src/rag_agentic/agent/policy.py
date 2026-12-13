"""Agent action policy shared by tool discovery and execution.

Risk is classified independently from reachability. This module only decides
whether an already available action may run automatically, requires consent,
or must be hidden/refused at the active access level.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


RISK_READ = "read"
RISK_PROBE = "probe"
RISK_WRITE = "write"
RISK_DESTRUCTIVE = "destructive"
ACCESS_READ_ONLY = "read_only"
ACCESS_CONFIRM = "confirm"
ACCESS_AUTO_WRITE = "auto_write"

_RISK_RANK = {
    RISK_READ: 1,
    RISK_PROBE: 2,
    RISK_WRITE: 3,
    RISK_DESTRUCTIVE: 4,
}


class Verdict(Enum):
    """Policy action for one tool invocation."""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True)
class Action:
    risk: str
    always: bool = False


@dataclass(frozen=True)
class Rules:
    level: str


def valid_risk(risk: str) -> bool:
    return risk in _RISK_RANK


def risk_above(risk: str, other: str) -> bool:
    """Return whether risk outranks other; unknown risks rank below known."""
    return _RISK_RANK.get(risk, 0) > _RISK_RANK.get(other, 0)


def decide(action: Action, rules: Rules) -> Verdict:
    """Match Go's policy.Decide for effective access and required approvals."""
    if not offered(rules.level, action.risk):
        return Verdict.DENY
    if action.always:
        return Verdict.ASK
    if action.risk in (RISK_READ, RISK_PROBE):
        return Verdict.ALLOW
    if action.risk == RISK_WRITE and rules.level == ACCESS_AUTO_WRITE:
        return Verdict.ALLOW
    return Verdict.ASK


def grantable(action: Action) -> bool:
    """Only optional, recoverable writes may be remembered in a session."""
    return action.risk == RISK_WRITE and not action.always


def pregrantable(action: Action) -> bool:
    """Standing automation grants may cover writes and destructive actions."""
    return action.risk in (RISK_WRITE, RISK_DESTRUCTIVE) and not action.always


def covers(granted_risk: str, requested_risk: str) -> bool:
    """A remembered grant cannot authorize a higher risk than it covers."""
    return valid_risk(requested_risk) and not risk_above(requested_risk, granted_risk)


def offered(level: str, risk: str) -> bool:
    """Whether an action is exposed to the model at this access level."""
    return level != ACCESS_READ_ONLY or risk in (RISK_READ, RISK_PROBE)
