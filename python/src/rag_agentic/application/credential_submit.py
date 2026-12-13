"""Turn an authenticated secure-form submission into an opaque prompt handle."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

from rag_agentic.agent.prompt_broker import PromptResolution, ResolveRequest
from rag_agentic.application.credential_handles import (
    CredentialHandleStore,
    CredentialOwner,
    CredentialUnavailable,
    NewCredentialHandle,
)
from rag_agentic.models.agent_prompt import PROMPT_KIND_SECURE_FORM, AgentPrompt
from rag_agentic.models.secure_form import (
    SECURE_FORM_FIELD_PASSWORD,
    SECURE_FORM_FIELD_USERNAME,
    SECURE_FORM_KIND_LOGIN,
    SECURE_FORM_MAX_VALUE_BYTES,
    SecretField,
    SecureFormPromptRequest,
    SecureFormPromptResponse,
    intersect_domains,
)

ACTION_SUBMIT = "submit"
ACTION_DECLINE = "decline"
CHOICE_USE_ONCE = "use_once"
CHOICE_SAVE = "save"
CHOICE_SAVED = "saved"
logger = logging.getLogger(__name__)


class CredentialSubmissionError(ValueError):
    """Safe, user-facing rejection that never includes submitted values."""


class PromptNotFound(LookupError):
    pass


class PromptOwnerMismatch(PermissionError):
    pass


class PromptAlreadyClosed(RuntimeError):
    pass


class CredentialSubmissionFailure(RuntimeError):
    """Submission failed, with the save-then-close race surfaced to the API."""

    def __init__(self, message: str, *, saved_but_closed: bool = False) -> None:
        super().__init__(message)
        self.saved_but_closed = saved_but_closed


@dataclass
class SavedCredential:
    id: str
    site: str
    domains: list[str]
    username: str


class CredentialVault(Protocol):
    def upsert(self, owner: CredentialOwner, *, site: str, domains: list[str], username: str, password: str) -> SavedCredential: ...
    def get(self, owner: CredentialOwner, item_id: str) -> SavedCredential: ...


class SecureFormPromptGate(Protocol):
    def secure_form_prompt(self, prompt_id: str) -> AgentPrompt | None: ...
    def resolve_secure_form(self, request: ResolveRequest) -> PromptResolution: ...


@dataclass
class CredentialSubmitRequest:
    prompt_id: str
    action: str
    choice: str = ""
    vault_item_id: str = ""
    values: dict[str, str] = field(default_factory=dict)


@dataclass
class CredentialSubmitResult:
    resolution: PromptResolution | None = None


@dataclass
class _Draft:
    domains: list[str]
    fields: list[SecretField]
    username: str
    vault_item_id: str = ""


class CredentialSubmitter:
    """Validate a secure form and persist only an encrypted handle to its prompt."""

    def __init__(self, gate: SecureFormPromptGate, vault: CredentialVault, handles: CredentialHandleStore) -> None:
        if gate is None or vault is None or handles is None:
            raise ValueError("secure form submission requires prompt gate, vault and handle store")
        self.gate = gate
        self.vault = vault
        self.handles = handles

    def submit(
        self, owner: CredentialOwner, request: CredentialSubmitRequest,
    ) -> CredentialSubmitResult:
        if not self.handles.available():
            raise CredentialUnavailable("saved credentials are not enabled on this server")
        prompt = self.gate.secure_form_prompt(request.prompt_id)
        if prompt is None or prompt.kind != PROMPT_KIND_SECURE_FORM:
            raise PromptNotFound("secure form prompt not found")
        if prompt.tenant_id != owner.tenant_id:
            raise PromptOwnerMismatch("workspace mismatch for secure form")
        if not prompt.user_id or prompt.user_id != owner.user_id:
            raise PromptOwnerMismatch("user mismatch for secure form")
        if not prompt.is_open():
            raise PromptAlreadyClosed("secure form prompt already resolved")
        if not isinstance(prompt.request, dict):
            raise RuntimeError("read secure form request")
        form = SecureFormPromptRequest.from_wire(prompt.request)
        form.validate()
        if request.action == ACTION_DECLINE:
            return self._resolve(owner, prompt, SecureFormPromptResponse(declined=True))
        if request.action != ACTION_SUBMIT:
            raise CredentialSubmissionError('action must be "submit" or "decline"')
        draft = self._prepare(owner, form, request)
        try:
            handle = self.handles.create(NewCredentialHandle(
                owner=owner,
                session_id=prompt.session_id,
                domains=draft.domains,
                vault_item_id=draft.vault_item_id,
                fields=draft.fields,
            ))
        except Exception as exc:
            if request.choice == CHOICE_SAVE:
                raise CredentialSubmissionFailure("credential was saved but the form could not be resolved", saved_but_closed=True) from exc
            raise
        response = SecureFormPromptResponse(
            handle=handle,
            fields=[item.name for item in draft.fields],
            username=draft.username,
            saved=request.choice != CHOICE_USE_ONCE,
        )
        try:
            result = self._resolve(owner, prompt, response)
        except Exception as exc:
            try:
                self.handles.discard(prompt.session_id, handle)
            except Exception:
                logger.warning("could not discard orphan secure-form handle", exc_info=True)
            if request.choice == CHOICE_SAVE:
                raise CredentialSubmissionFailure("credential was saved but the form could not be resolved", saved_but_closed=True) from exc
            raise
        return result

    def _resolve(
        self,
        owner: CredentialOwner,
        prompt: AgentPrompt,
        response: SecureFormPromptResponse,
    ) -> CredentialSubmitResult:
        resolution = self.gate.resolve_secure_form(ResolveRequest(
            tenant_id=owner.tenant_id,
            user_id=owner.user_id,
            session_id=prompt.session_id,
            kind=PROMPT_KIND_SECURE_FORM,
            prompt_id=prompt.id,
            response=response.to_wire(),
        ))
        return CredentialSubmitResult(resolution=resolution)

    def _prepare(
        self,
        owner: CredentialOwner,
        form: SecureFormPromptRequest,
        request: CredentialSubmitRequest,
    ) -> _Draft:
        if not isinstance(request.values, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in request.values.items()):
            raise CredentialSubmissionError("values must map field names to strings")
        if request.choice == CHOICE_USE_ONCE:
            allowed = set(form.field_names())
        elif request.choice == CHOICE_SAVE:
            if not form.allows_save():
                raise CredentialSubmissionError("this form cannot be saved")
            allowed = set(form.field_names())
        elif request.choice == CHOICE_SAVED:
            if form.kind != SECURE_FORM_KIND_LOGIN:
                raise CredentialSubmissionError("this form has no login to choose")
            allowed = set(form.extra_names())
        else:
            raise CredentialSubmissionError('choice must be "use_once", "save" or "saved"')

        for name, value in request.values.items():
            if name not in allowed:
                raise CredentialSubmissionError(f"field {name!r} is not part of this form")
            if len(value.encode("utf-8")) > SECURE_FORM_MAX_VALUE_BYTES:
                raise CredentialSubmissionError(f"field {name!r} exceeds {SECURE_FORM_MAX_VALUE_BYTES} bytes")
        for name in allowed:
            if form.field_required(name) and not request.values.get(name, "").strip():
                raise CredentialSubmissionError(f"field {name!r} is required")

        domains = list(form.domains)
        username = request.values.get(SECURE_FORM_FIELD_USERNAME, "").strip()
        vault_item_id = ""
        if request.choice == CHOICE_SAVE:
            item = self.vault.upsert(
                owner, site=form.site, domains=form.domains, username=username,
                password=request.values.get(SECURE_FORM_FIELD_PASSWORD, ""),
            )
            vault_item_id = item.id
            domains = intersect_domains(item.domains, form.domains)
        elif request.choice == CHOICE_SAVED:
            item = self.vault.get(owner, request.vault_item_id)
            if item.site != form.site:
                raise CredentialSubmissionError("the saved credential belongs to another site")
            domains = intersect_domains(item.domains, form.domains)
            if not domains:
                raise CredentialSubmissionError("the saved credential is not allowed on any requested domain")
            vault_item_id = item.id
            username = item.username

        fields = []
        for name in form.field_names():
            field_type = form.field_type(name)
            if name == SECURE_FORM_FIELD_USERNAME:
                fields.append(SecretField(name, field_type or "text", username))
            elif name == SECURE_FORM_FIELD_PASSWORD and vault_item_id:
                fields.append(SecretField(name, field_type or "password", ""))
            elif request.values.get(name, ""):
                fields.append(SecretField(name, field_type or "text", request.values[name]))
        return _Draft(domains, fields, username if form.has_part(SECURE_FORM_FIELD_USERNAME) else "", vault_item_id)
