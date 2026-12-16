"""Tool approval adapter over the durable human-in-the-loop broker."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import Event
from typing import Any, Callable, Mapping, Protocol

from rag_agentic.agent.mcp_risk import MCPApprovalPolicy, MCPTool, declared_risk
from rag_agentic.agent.policy import Action, Rules, Verdict, covers, decide
from rag_agentic.agent.prompt_broker import (
    PromptBroker,
    PromptOutcome,
    PromptSpec,
    ResolveRequest,
    SuspendSpec,
)
from rag_agentic.models.agent_prompt import (
    PROMPT_DONE,
    PROMPT_EXECUTING,
    PROMPT_KIND_MCP_OAUTH,
    PROMPT_KIND_TOOL_APPROVAL,
    AgentPrompt,
    PromptSuspension,
)
from rag_agentic.models.agent_grant import (
    GRANT_LAPSE_REVOKED,
    GRANT_SCOPE_SESSION,
    AgentGrant,
    GrantScope,
    current_grant_scope,
    current_standing_grant_scope,
)
from rag_agentic.models.approval import (
    MCPOAuthPromptRequest,
    ToolApprovalPromptRequest,
    ToolApprovalPromptResponse,
    validate_mcp_oauth_response,
    validate_tool_approval_response,
)

logger = logging.getLogger(__name__)

UNATTENDED_APPROVAL_REASON = "it needs the user's approval, which nobody can give in this run"
DEFERRED_APPROVAL_REASON = "it needs the user's approval, and this run cannot wait for it"
HOST_APPROVAL_KIND_COMMAND = "host_command"
ANSWERABLE_PROMPT_KINDS = frozenset({"ask_user", PROMPT_KIND_TOOL_APPROVAL, "page_action"})


@dataclass
class ApprovalDecision:
    pending_id: str = ""
    approved: bool = False
    modified_args: Mapping[str, Any] | None = None
    reason: str = ""
    timed_out: bool = False
    context_canceled: bool = False
    allow_in_session: bool = False
    granted: bool = False
    suspended: PromptSuspension | None = None
    scope: str = ""
    access: str = ""
    _owner_instance: str = ""
    _answered: bool = False


PromptEmitter = Callable[[dict[str, Any]], None]


class GrantStore(Protocol):
    def find_grant(self, tenant_id: int, user_id: str, scope: GrantScope, key: str) -> AgentGrant | None: ...
    def save_grant(self, grant: AgentGrant) -> None: ...
    def touch_grant(self, grant_id: str, at: datetime) -> None: ...


@dataclass
class PendingApprovalRequest:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    emit: PromptEmitter | None
    service_id: str = ""
    service_name: str = ""
    mcp_tool_name: str = ""
    registered_tool_name: str = ""
    description: str = ""
    args: Any = None
    grant: str = ""
    grant_scope: str = ""
    grant_lapsed: str = ""
    grant_risk: str = ""
    grant_label: str = ""
    snapshot: Any = None
    snapshot_version: int = 0
    run_mode: str = "interactive"
    approval_kind: str = ""
    host: Mapping[str, Any] | None = None
    cancellation_event: Event | None = None


@dataclass
class OAuthApprovalRequest:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str
    request_id: str
    tool_call_id: str
    service_id: str
    service_name: str
    mcp_tool_name: str
    emit: PromptEmitter | None
    wait_timeout: float = 0


class ApprovalGate:
    """Apply MCP policy, raise approval prompts, and claim decisions once."""

    def __init__(
        self,
        broker: PromptBroker,
        mcp_policy: MCPApprovalPolicy | None = None,
        *,
        timeout: float = 10 * 60,
        hot_wait: float = 30,
        grant_store: GrantStore | None = None,
    ) -> None:
        if timeout <= 0 or hot_wait < 0:
            raise ValueError("approval timeout must be positive and hot wait non-negative")
        self.broker = broker
        self.mcp_policy = mcp_policy
        self.timeout = timeout
        self.hot_wait = hot_wait
        self.grant_store = grant_store
        self.broker.register_kind(PROMPT_KIND_TOOL_APPROVAL, validate_tool_approval_response)
        self.broker.register_kind(PROMPT_KIND_MCP_OAUTH, validate_mcp_oauth_response)

    def action(self, tenant_id: int, service_id: str, tool: MCPTool | None) -> Action:
        if self.mcp_policy is None:
            return Action(declared_risk(tool))
        return self.mcp_policy.action(tenant_id, service_id, tool)

    def verdict(self, level: str, tenant_id: int, service_id: str, tool: MCPTool | None) -> Verdict:
        return _decide(self.action(tenant_id, service_id, tool), level)

    def is_enabled(self, tenant_id: int, service_id: str, tool_name: str) -> bool:
        return self.mcp_policy.is_enabled(tenant_id, service_id, tool_name) if self.mcp_policy else True

    def request_and_wait(self, request: PendingApprovalRequest) -> ApprovalDecision:
        return self._request_tool_approval(request)

    def request_builtin_approval(self, request: PendingApprovalRequest) -> ApprovalDecision:
        return self._request_tool_approval(request)

    def _request_tool_approval(
        self, request: PendingApprovalRequest,
    ) -> ApprovalDecision:
        granted, lapsed = self._has_grant(request)
        if granted:
            return ApprovalDecision(approved=True, granted=True)
        if request.run_mode == "unattended":
            return ApprovalDecision(reason=UNATTENDED_APPROVAL_REASON)
        if request.run_mode == "deferred" and request.snapshot is None:
            return ApprovalDecision(reason=DEFERRED_APPROVAL_REASON)
        if request.emit is None:
            raise ValueError("tool approval requires an event emitter")

        args = _decode_args(request.args)
        suspend = _suspend_spec(request.snapshot, request.snapshot_version)
        timeout = self.timeout
        fallback = self.timeout
        if suspend is not None:
            timeout = self.hot_wait
        if request.run_mode == "deferred":
            timeout = fallback = 0

        prompt_request = ToolApprovalPromptRequest(
            service_id=request.service_id,
            service_name=request.service_name,
            mcp_tool_name=request.mcp_tool_name,
            registered_tool_name=request.registered_tool_name,
            description=request.description,
            args=args,
            grant=request.grant,
            grant_scope=request.grant_scope if request.grant_risk in ("", "write") else "",
            grant_lapsed=lapsed or request.grant_lapsed,
            grant_risk=(request.grant_risk or "write") if request.grant else "",
            grant_label=request.grant_label if request.grant else "",
        )
        prompt = AgentPrompt(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_id=request.session_id,
            assistant_message_id=request.assistant_message_id,
            request_id=request.request_id,
            kind=PROMPT_KIND_TOOL_APPROVAL,
            tool_call_id=request.tool_call_id,
            request=prompt_request.to_wire(),
        )

        def emit(raised: AgentPrompt) -> None:
            wait = timeout if raised.suspendable else fallback
            payload = {
                "pending_id": raised.id,
                "tenant_id": request.tenant_id,
                "session_id": request.session_id,
                "assistant_message_id": request.assistant_message_id,
                "service_id": request.service_id,
                "service_name": request.service_name,
                "mcp_tool_name": request.mcp_tool_name,
                "registered_tool_name": request.registered_tool_name,
                "description": request.description,
                "args": args,
                "args_json": _args_json(request.args),
                "grant_scope": prompt_request.grant_scope,
                "grant_lapsed": prompt_request.grant_lapsed,
                "timeout_seconds": max(int(wait), 1),
                "hot_wait_seconds": max(int(wait), 1),
                "suspendable": raised.suspendable,
                "requested_at_unix": int(datetime.now(timezone.utc).timestamp()),
                "tool_call_id": request.tool_call_id,
                "request_id": request.request_id,
            }
            if request.approval_kind:
                payload["kind"] = request.approval_kind
            if request.host is not None:
                payload["host"] = dict(request.host)
            request.emit(_event(
                raised.id + "-approval-required", "tool_approval_required",
                request.session_id, payload, request.assistant_message_id, request.request_id,
            ))

        outcome = self.broker.await_prompt(PromptSpec(
            prompt=prompt,
            timeout=timeout,
            timeout_reason="approval timeout",
            emit=emit,
            suspend=suspend,
            fallback_timeout=fallback,
        ), canceled=request.cancellation_event)
        if outcome.suspended:
            return _suspended_decision(outcome, PROMPT_KIND_TOOL_APPROVAL)
        decision = _tool_decision(outcome)
        if outcome.canceled and decision.approved:
            decision.approved = False
            decision.modified_args = None
            decision.scope = ""
            decision.access = ""
            decision.reason = "request canceled"
            decision.context_canceled = True
        self._consume_tool_decision(decision, outcome.prompt, request.emit)
        return decision

    def request_oauth_and_wait(self, request: OAuthApprovalRequest) -> ApprovalDecision:
        """Wait for a trusted OAuth callback to confirm service authorization."""
        if request.emit is None:
            raise ValueError("OAuth approval requires an event emitter")
        wait = request.wait_timeout if request.wait_timeout > 0 else self.timeout
        prompt_request = MCPOAuthPromptRequest(
            service_id=request.service_id,
            service_name=request.service_name,
            mcp_tool_name=request.mcp_tool_name,
        )
        prompt = AgentPrompt(
            tenant_id=request.tenant_id,
            user_id=request.user_id,
            session_id=request.session_id,
            assistant_message_id=request.assistant_message_id,
            request_id=request.request_id,
            kind=PROMPT_KIND_MCP_OAUTH,
            tool_call_id=request.tool_call_id,
            request=prompt_request.to_wire(),
        )

        def emit(raised: AgentPrompt) -> None:
            request.emit(_event(
                raised.id + "-mcp-oauth-required", "mcp_oauth_required", request.session_id,
                {
                    "pending_id": raised.id,
                    "tenant_id": request.tenant_id,
                    "session_id": request.session_id,
                    "assistant_message_id": request.assistant_message_id,
                    "service_id": request.service_id,
                    "service_name": request.service_name,
                    "mcp_tool_name": request.mcp_tool_name,
                    "timeout_seconds": max(int(wait), 1),
                    "requested_at_unix": int(datetime.now(timezone.utc).timestamp()),
                    "tool_call_id": request.tool_call_id,
                    "request_id": request.request_id,
                },
                request.assistant_message_id,
                request.request_id,
            ))

        outcome = self.broker.await_prompt(PromptSpec(
            prompt=prompt,
            timeout=wait,
            timeout_reason="authorization timeout",
            emit=emit,
        ))
        decision = _oauth_decision(outcome)
        consume_error = None
        try:
            consumed = self.broker.consume(
                decision.pending_id, PROMPT_DONE, decision._owner_instance,
            )
        except Exception as exc:
            logger.warning("could not confirm OAuth prompt consumption %s", decision.pending_id, exc_info=True)
            consumed, consume_error = False, exc
        if not consumed and decision._answered:
            decision.approved = False
            decision.reason = (
                "could not confirm authorization; tool was not retried"
                if consume_error is not None
                else "authorization is no longer owned or was already consumed"
            )
        request.emit(_event(
            decision.pending_id + "-mcp-oauth-resolved", "mcp_oauth_resolved",
            request.session_id,
            {
                "pending_id": decision.pending_id,
                "service_id": request.service_id,
                "authorized": decision.approved,
                "reason": decision.reason,
                "timed_out": decision.timed_out,
                "canceled": decision.context_canceled,
            },
            request.assistant_message_id,
            request.request_id,
        ))
        return decision

    def resume_decision(self, prompt: AgentPrompt, emit: PromptEmitter | None = None) -> ApprovalDecision:
        decision = _tool_decision(PromptOutcome(prompt=prompt, answered=True))
        self._consume_tool_decision(decision, prompt, emit)
        return decision

    def _consume_tool_decision(
        self,
        decision: ApprovalDecision,
        prompt: AgentPrompt,
        emit: PromptEmitter | None,
    ) -> None:
        target = PROMPT_EXECUTING if decision.approved else PROMPT_DONE
        consume_error = None
        try:
            consumed = self.broker.consume(decision.pending_id, target, decision._owner_instance)
        except Exception as exc:
            logger.warning("could not confirm agent prompt consumption %s", decision.pending_id, exc_info=True)
            consumed, consume_error = False, exc
        if not consumed and decision._answered:
            decision.approved = False
            decision.modified_args = None
            decision.scope = ""
            decision.access = ""
            decision.reason = "approval is no longer owned or was already consumed"
            if consume_error is None:
                decision.suspended = PromptSuspension(
                    prompt_id=decision.pending_id, kind=PROMPT_KIND_TOOL_APPROVAL, detached=True,
                )
                return
            decision.reason = "could not confirm tool approval; tool was not executed"
        elif consumed and decision.approved and decision.allow_in_session:
            self._remember_grant(decision, prompt)
        if emit is not None:
            emit(_event(
                decision.pending_id + "-approval-resolved", "tool_approval_resolved",
                prompt.session_id,
                {
                    "pending_id": decision.pending_id,
                    "approved": decision.approved,
                    "reason": decision.reason,
                    "timed_out": decision.timed_out,
                    "canceled": decision.context_canceled,
                    "scope": decision.scope,
                },
                prompt.assistant_message_id,
                prompt.request_id,
            ))

    def _has_grant(self, request: PendingApprovalRequest) -> tuple[bool, str]:
        store = self.grant_store
        if store is None or not request.grant or not request.user_id or request.tenant_id == 0:
            return False, ""
        scopes: list[GrantScope] = []
        run_scope = current_grant_scope()
        if run_scope is not None:
            scopes.append(run_scope)
        elif request.session_id:
            scopes.append(GrantScope(GRANT_SCOPE_SESSION, request.session_id))
        standing = current_standing_grant_scope()
        if standing is not None:
            scopes.append(standing)
        first_lapse = ""
        for scope in scopes:
            try:
                grant = store.find_grant(request.tenant_id, request.user_id, scope, request.grant)
            except Exception:
                logger.warning("read agent approval grant", exc_info=True)
                continue
            if grant is None or not covers(grant.risk, request.grant_risk or "write"):
                continue
            lapse = grant.lapse_at(datetime.now(timezone.utc), scope.binding_hash)
            if lapse:
                if lapse == GRANT_LAPSE_REVOKED:
                    continue
                if not first_lapse:
                    first_lapse = lapse
                continue
            try:
                store.touch_grant(grant.id, datetime.now(timezone.utc))
            except Exception:
                logger.warning("record agent approval grant use", exc_info=True)
            return True, ""
        return False, first_lapse

    def _remember_grant(self, decision: ApprovalDecision, prompt: AgentPrompt) -> None:
        if self.grant_store is None or not decision.approved or not decision.allow_in_session:
            return
        try:
            request = ToolApprovalPromptRequest.from_wire(prompt.request)
            if not request.grant:
                return
            scope = current_grant_scope()
            if scope is None and prompt.session_id:
                scope = GrantScope(GRANT_SCOPE_SESSION, prompt.session_id)
            if scope is None or prompt.tenant_id == 0 or not prompt.user_id:
                return
            self.grant_store.save_grant(AgentGrant(
                tenant_id=prompt.tenant_id,
                user_id=prompt.user_id,
                scope=scope.scope,
                scope_id=scope.scope_id,
                grant_key=request.grant,
                label=request.grant_scope,
                binding_hash=scope.binding_hash,
                prompt_id=prompt.id,
                risk="write",
            ))
        except Exception:
            logger.warning("remember agent approval grant", exc_info=True)

    def mark_executed(self, pending_id: str) -> None:
        self.broker.mark_executed(pending_id)

    def resolve_for_resume(
        self,
        *,
        tenant_id: int,
        user_id: str,
        pending_id: str,
        approved: bool,
        reason: str = "",
        modified_args: Mapping[str, Any] | None = None,
        allow_in_session: bool = False,
        scope: str = "",
        access: str = "",
        session_id: str = "",
        kind: str = PROMPT_KIND_TOOL_APPROVAL,
    ):
        if kind == PROMPT_KIND_TOOL_APPROVAL:
            response = ToolApprovalPromptResponse(
                approved=approved,
                modified_args=dict(modified_args) if approved and modified_args is not None else None,
                reason=reason,
                allow_in_session=approved and allow_in_session,
                scope=scope,
                access=access,
            ).to_wire()
        elif kind == PROMPT_KIND_MCP_OAUTH:
            response = {"authorized": approved, "reason": reason} if reason else {"authorized": approved}
        else:
            raise ValueError(f"unsupported approval prompt kind {kind!r}")
        return self.broker.resolve(ResolveRequest(
            tenant_id=tenant_id,
            user_id=user_id,
            session_id=session_id,
            kind=kind,
            prompt_id=pending_id,
            response=response,
        ))

    def resolve_response(self, request: ResolveRequest):
        if request.kind not in ANSWERABLE_PROMPT_KINDS:
            raise ValueError(f"prompt kind {request.kind!r} cannot be answered here")
        return self.broker.resolve(request)


def _tool_decision(outcome: PromptOutcome) -> ApprovalDecision:
    prompt = outcome.prompt
    if prompt is None:
        raise ValueError("approval outcome is missing its prompt")
    decision = ApprovalDecision(
        pending_id=prompt.id,
        reason=outcome.reason,
        timed_out=outcome.timed_out,
        context_canceled=outcome.canceled,
        _owner_instance=prompt.owner_instance,
        _answered=outcome.answered,
    )
    if not outcome.answered:
        return decision
    try:
        response = prompt.response
        if isinstance(response, str):
            response = json.loads(response)
        validate_tool_approval_response(prompt.request, response)
        decision.approved = response["approved"]
        decision.reason = response.get("reason", "")
        decision.scope = response.get("scope", "")
        decision.access = response.get("access", "")
        decision.modified_args = response.get("modified_args") if decision.approved else None
        decision.allow_in_session = decision.approved and response.get("allow_in_session", False)
    except (TypeError, ValueError, json.JSONDecodeError):
        decision.reason = "unreadable approval response"
    return decision


def _suspended_decision(outcome: PromptOutcome, kind: str) -> ApprovalDecision:
    if outcome.prompt is None:
        raise ValueError("suspended outcome is missing its prompt")
    return ApprovalDecision(
        pending_id=outcome.prompt.id,
        suspended=PromptSuspension(
            prompt_id=outcome.prompt.id,
            kind=kind,
            expires_at=outcome.expires_at,
            detached=outcome.detached,
        ),
    )


def _oauth_decision(outcome: PromptOutcome) -> ApprovalDecision:
    prompt = outcome.prompt
    if prompt is None:
        raise ValueError("OAuth outcome is missing its prompt")
    decision = ApprovalDecision(
        pending_id=prompt.id,
        reason=outcome.reason,
        timed_out=outcome.timed_out,
        context_canceled=outcome.canceled,
        _owner_instance=prompt.owner_instance,
        _answered=outcome.answered,
    )
    if not outcome.answered:
        return decision
    response = prompt.response
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except json.JSONDecodeError:
            response = None
    if not isinstance(response, Mapping):
        decision.reason = "unreadable authorization response"
        return decision
    decision.approved = response.get("authorized", False) is True
    decision.reason = response.get("reason", "") if isinstance(response.get("reason", ""), str) else "unreadable authorization response"
    return decision


def _event(
    event_id: str,
    event_type: str,
    session_id: str,
    data: dict[str, Any],
    assistant_message_id: str,
    request_id: str,
) -> dict[str, Any]:
    return {
        "id": event_id,
        "type": event_type,
        "session_id": session_id,
        "data": data,
        "metadata": {"assistant_message_id": assistant_message_id, "pending_id": data["pending_id"]},
        "request_id": request_id,
    }


def _decode_args(args: Any) -> Any:
    if args is None:
        return None
    if isinstance(args, str):
        return json.loads(args)
    return args


def _args_json(args: Any) -> str:
    if args is None:
        return ""
    return args if isinstance(args, str) else json.dumps(args, separators=(",", ":"))


def _suspend_spec(snapshot: Any, version: int) -> SuspendSpec | None:
    if snapshot is None:
        return None
    if isinstance(snapshot, bytes):
        snapshot = json.loads(snapshot)
    elif isinstance(snapshot, str):
        snapshot = json.loads(snapshot)
    return SuspendSpec(snapshot=snapshot, snapshot_version=version)


def _decide(action: Action, level: str) -> Verdict:
    return decide(action, Rules(level))
