"""Agent tools for collecting and filling secure credential forms."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urlsplit

from rag_agentic.agent.secure_form_gate import SecureFormAnswer, SecureFormRequest
from rag_agentic.application.credential_handles import CredentialUnavailable, SecretHandleNotFound
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.agent_prompt import AgentPrompt, PROMPT_KIND_SECURE_FORM
from rag_agentic.models.api import FunctionDef, Tool
from rag_agentic.models.secure_form import (
    SECRET_FILL_CREDENTIAL_UNAVAILABLE,
    SECRET_FILL_FILLED,
    SECRET_FILL_HANDLE_EXPIRED,
    SECRET_FILL_HOST_MISMATCH,
    SECRET_FILL_INSECURE_ORIGIN,
    SECRET_FILL_NOT_EDITABLE,
    SECRET_FILL_NOT_PASSWORD_FIELD,
    SECRET_FILL_PAGE_CHANGED,
    SECRET_FILL_REF_NOT_FOUND,
    SECRET_FILL_VERIFY_FAILED,
    SecretFillField,
    SecretFillRequest,
    SecretFillResult,
    SecureFormPromptRequest,
    ResolvedSecret,
    valid_secret_handle,
)

logger = logging.getLogger(__name__)
_SECRET_REF = re.compile(r"^@?e[0-9]{1,6}$")
TOOL_REQUEST_SECURE_FORM = "request_secure_form"
TOOL_BROWSER_FILL_SECRET = "browser_fill_secret"

_SECURE_FORM_PARAMETERS = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": 200},
        "kind": {"type": "string", "enum": ["login"]},
        "site": {"type": "string"},
        "domains": {"type": "array", "maxItems": 5, "items": {"type": "string"}},
        "parts": {"type": "array", "items": {"type": "string", "enum": ["username", "password"]}},
        "prefill": {"type": "object", "properties": {"username": {"type": "string"}}},
        "extra": {
            "type": "array", "maxItems": 12,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "label": {"type": "string", "maxLength": 200},
                    "type": {"type": "string", "enum": ["text", "email", "password", "one_time_code", "number"]},
                    "required": {"type": "boolean"},
                },
                "required": ["name", "type"],
            },
        },
        "allow_save": {"type": "boolean"},
    },
    "required": ["title", "site"],
}
_BROWSER_FILL_PARAMETERS = {
    "type": "object",
    "properties": {
        "handle": {"type": "string", "description": "Handle from request_secure_form, e.g. cred_1"},
        "targets": {
            "type": "object", "additionalProperties": {"type": "string"},
            "description": "Field name mapped to its ref from the latest browser snapshot",
        },
    },
    "required": ["handle", "targets"],
}


def secure_form_tool_definitions() -> list[Tool]:
    """Return model-facing definitions matching the Go secure-form tools."""
    return [
        Tool(type="function", function=FunctionDef(
            name=TOOL_REQUEST_SECURE_FORM,
            description=(
                "Ask the user for credentials or verification codes through a secure card. "
                "The model receives an opaque handle, never credential values. Never ask for passwords or codes in chat."
            ),
            parameters=_SECURE_FORM_PARAMETERS,
        )),
        Tool(type="function", function=FunctionDef(
            name=TOOL_BROWSER_FILL_SECRET,
            description=(
                "Fill selected current snapshot refs from a secure credential handle. Values only go to "
                "user-approved https domains; passwords only go into password inputs. The page is not submitted."
            ),
            parameters=_BROWSER_FILL_PARAMETERS,
        )),
    ]


def bind_secure_form_tools(
    asker: SecureFormAsker | None,
    handles: SecretHandles | None,
    browser: SecureBrowser | None,
    context: SecureToolContext,
) -> dict[str, Callable[[Mapping[str, Any]], ToolResult]]:
    """Bind turn-scoped identity and capabilities as round-runner handlers."""
    request_tool = RequestSecureFormTool(asker, browser)
    fill_tool = BrowserFillSecretTool(handles, browser)
    return {
        TOOL_REQUEST_SECURE_FORM: lambda arguments: request_tool.execute(arguments, context),
        TOOL_BROWSER_FILL_SECRET: lambda arguments: fill_tool.execute(arguments, context),
    }


class SecureFormAsker(Protocol):
    def request_secure_form(self, request: SecureFormRequest) -> SecureFormAnswer: ...
    def resume_secure_form(self, prompt: AgentPrompt, emit=None) -> SecureFormAnswer: ...


class SecretHandles(Protocol):
    def resolve(self, tenant_id: int, user_id: str, session_id: str, handle: str) -> ResolvedSecret: ...
    def complete(self, tenant_id: int, user_id: str, session_id: str, handle: str, vault_item_id: str = "") -> None: ...


class SecureBrowser(Protocol):
    def current_page(self, session_id: str) -> Any: ...
    def fill_secret(self, session_id: str, request: SecretFillRequest) -> SecretFillResult: ...


@dataclass
class SecureToolContext:
    tenant_id: int
    user_id: str
    session_id: str
    assistant_message_id: str = ""
    request_id: str = ""
    tool_call_id: str = ""
    attended: bool = False
    emit: Callable[[dict[str, Any]], None] | None = None
    answered_prompt: AgentPrompt | None = None
    snapshot: Callable[[], tuple[Any, int]] | None = None


class SecretFillHelperMissing(RuntimeError):
    """The active sandbox image does not include its secure fill helper."""


class RequestSecureFormTool:
    """Ask an in-person user for credentials without returning values to the model."""

    def __init__(self, asker: SecureFormAsker | None, browser: SecureBrowser | None) -> None:
        self.asker = asker
        self.browser = browser

    def execute(self, arguments: Mapping[str, Any] | bytes | str, context: SecureToolContext) -> ToolResult:
        try:
            wire = _arguments(arguments)
            form = SecureFormPromptRequest.from_wire(wire)
            form.observed_origin = ""
            form.validate()
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Invalid form: {exc}")

        resumed = context.answered_prompt is not None and context.answered_prompt.kind == PROMPT_KIND_SECURE_FORM
        if not resumed and (not context.attended or context.emit is None or self.asker is None):
            return ToolResult(
                success=True,
                output=(
                    "This conversation cannot show a secure credential form. Ask the user to open the Desktop "
                    "tab and type the credentials into the browser themselves, then end your turn. "
                    "Never ask for passwords or codes in the chat."
                ),
            )
        if self.asker is None:
            return ToolResult(success=False, error="secure credential forms are unavailable")

        if resumed:
            answer = self.asker.resume_secure_form(context.answered_prompt, context.emit)
        else:
            form.observed_origin = _page_origin(self.browser, context.session_id)
            snapshot, version = None, 0
            if context.snapshot is not None:
                try:
                    snapshot, version = context.snapshot()
                except Exception:
                    logger.warning("could not capture secure-form run snapshot", exc_info=True)
            try:
                answer = self.asker.request_secure_form(SecureFormRequest(
                    tenant_id=context.tenant_id,
                    user_id=context.user_id,
                    session_id=context.session_id,
                    assistant_message_id=context.assistant_message_id,
                    request_id=context.request_id,
                    tool_call_id=context.tool_call_id,
                    form=form,
                    emit=context.emit,
                    snapshot=snapshot,
                    snapshot_version=version,
                ))
            except Exception as exc:
                return ToolResult(success=False, error=f"Showing the credential form failed: {exc}")
        return _secure_form_result(form, answer)


class BrowserFillSecretTool:
    """Resolve a handle, fill selected snapshot refs, and consume on full success."""

    def __init__(self, handles: SecretHandles | None, browser: SecureBrowser | None) -> None:
        self.handles = handles
        self.browser = browser

    def execute(self, arguments: Mapping[str, Any] | bytes | str, context: SecureToolContext) -> ToolResult:
        try:
            wire = _arguments(arguments)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            return ToolResult(success=False, error=f"Failed to parse args: {exc}")
        handle = wire.get("handle")
        targets = wire.get("targets")
        if not isinstance(handle, str):
            return ToolResult(success=False, error="handle must look like cred_1")
        handle = handle.strip()
        if not valid_secret_handle(handle):
            return ToolResult(success=False, error="handle must look like cred_1")
        if not isinstance(targets, Mapping) or not targets:
            return ToolResult(success=False, error="targets is required")
        normalized: dict[str, str] = {}
        for name, ref in targets.items():
            if not isinstance(name, str) or not isinstance(ref, str):
                return ToolResult(success=False, error="targets must map field names to snapshot refs")
            ref = ref.strip()
            if not _SECRET_REF.fullmatch(ref):
                return ToolResult(success=False, error=f"target {name!r}: {ref!r} is not a snapshot ref such as @e3")
            normalized[name] = "@" + ref.removeprefix("@")
        if not context.session_id or not context.user_id:
            return ToolResult(success=False, error="browser_fill_secret needs a conversation session")
        if self.handles is None or self.browser is None:
            return ToolResult(success=False, error="secure browser filling is unavailable")

        try:
            secret = self.handles.resolve(context.tenant_id, context.user_id, context.session_id, handle)
        except SecretHandleNotFound:
            order = sorted(normalized)
            return _fill_outcome(handle, order, {name: SECRET_FILL_HANDLE_EXPIRED for name in order})
        except CredentialUnavailable:
            order = sorted(normalized)
            return _fill_outcome(handle, order, {name: SECRET_FILL_CREDENTIAL_UNAVAILABLE for name in order})
        except Exception as exc:
            return ToolResult(success=False, error=f"Reading the credential handle failed: {exc}")

        names = [item.name for item in secret.fields]
        known = set(names)
        unknown = sorted(set(normalized) - known)
        if unknown:
            return ToolResult(
                success=False,
                error=f"unknown field(s) {', '.join(unknown)}; {handle} carries: {', '.join(names)}",
            )
        request = SecretFillRequest(
            domains=list(secret.domains),
            fields=[
                SecretFillField(item.name, normalized[item.name], item.type, item.value)
                for item in secret.fields if item.name in normalized
            ],
        )
        order = [item.name for item in request.fields]
        try:
            response = self.browser.fill_secret(context.session_id, request)
        except SecretFillHelperMissing as exc:
            return ToolResult(success=False, error=str(exc))
        except Exception as exc:
            return ToolResult(success=False, error=f"Filling the browser failed: {exc}")
        finally:
            for item in request.fields:
                item.value = ""
            for item in secret.fields:
                item.value = ""

        statuses = {name: response.fields.get(name) or SECRET_FILL_VERIFY_FAILED for name in order}
        if all(statuses.get(name) == SECRET_FILL_FILLED for name in names):
            try:
                self.handles.complete(
                    context.tenant_id, context.user_id, context.session_id, handle, secret.vault_item_id,
                )
            except Exception:
                logger.warning("could not complete credential handle %s", handle, exc_info=True)
        return _fill_outcome(handle, order, statuses)


def _arguments(value: Mapping[str, Any] | bytes | str) -> Mapping[str, Any]:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise ValueError("arguments must be an object")
    return value


def _page_origin(browser: SecureBrowser | None, session_id: str) -> str:
    if browser is None:
        return ""
    try:
        page = browser.current_page(session_id)
        raw = page if isinstance(page, str) else getattr(page, "url", "")
        parsed = urlsplit(raw)
        if parsed.scheme not in ("https", "http") or not parsed.netloc:
            return ""
        return f"{parsed.scheme}://{parsed.netloc}"
    except Exception:
        logger.warning("could not probe browser origin for credential form", exc_info=True)
        return ""


def _secure_form_result(form: SecureFormPromptRequest, answer: SecureFormAnswer) -> ToolResult:
    if answer.suspended is not None:
        return ToolResult(success=False, error="waiting for the user to submit credentials", suspend=answer.suspended)
    data: dict[str, Any] = {"display_type": "secure_form", "request": form.to_wire(), "answered": answer.answered}
    if not answer.answered:
        reason = answer.reason or "no answer"
        data.update({"reason": reason, "timed_out": answer.timed_out, "canceled": answer.canceled})
        return ToolResult(
            success=True,
            output=(f"The user did not provide credentials ({reason}). Do not ask for them in the chat; "
                    "continue without them or let the user sign in on the Desktop tab."),
            data=data,
        )
    response = answer.response
    data.update({"handle": response.handle, "fields": list(response.fields), "username": response.username, "saved": response.saved})
    output = (
        f"The user provided credentials for {form.site}.\n"
        f"handle: {response.handle}  fields: {', '.join(response.fields)}"
    )
    if response.username:
        output += f"  username: {response.username}"
    output += f"  saved: {str(response.saved).lower()}\nTake a fresh snapshot, then call browser_fill_secret with this handle."
    return ToolResult(success=True, output=output, data=data)


_FILL_HINTS = {
    SECRET_FILL_REF_NOT_FOUND: "Take a fresh snapshot and retry with the current refs.",
    SECRET_FILL_NOT_EDITABLE: "Take a fresh snapshot and retry with the ref of the input itself.",
    SECRET_FILL_HOST_MISMATCH: "The browser is not on a domain the user approved; nothing more was filled.",
    SECRET_FILL_INSECURE_ORIGIN: "The page is not https; values are not filled there.",
    SECRET_FILL_NOT_PASSWORD_FIELD: "Password values only go into password inputs; pick the password input's ref.",
    SECRET_FILL_PAGE_CHANGED: "The page loaded another document while filling; nothing more was filled. Take a fresh snapshot and retry.",
    SECRET_FILL_VERIFY_FAILED: "The input did not keep the value; take a fresh snapshot and retry.",
    SECRET_FILL_HANDLE_EXPIRED: "The handle expired or was used up; call request_secure_form again.",
    SECRET_FILL_CREDENTIAL_UNAVAILABLE: "The saved credential is gone or unreadable; call request_secure_form again.",
}


def _fill_outcome(handle: str, order: list[str], statuses: Mapping[str, str]) -> ToolResult:
    lines = [f"Fill results for {handle}:"]
    seen: set[str] = set()
    hints: list[str] = []
    for name in order:
        status = statuses.get(name, SECRET_FILL_VERIFY_FAILED)
        lines.append(f"- {name}: {status}")
        hint = _FILL_HINTS.get(status)
        if hint and status not in seen:
            seen.add(status)
            hints.append(hint)
    lines.extend(hints)
    return ToolResult(
        success=True,
        output="\n".join(lines),
        data={"display_type": "browser_fill_secret", "handle": handle, "fields": dict(statuses)},
    )
