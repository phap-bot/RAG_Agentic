"""Credential form contracts that keep submitted secret values off prompts."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

import tldextract

SECURE_FORM_MAX_TITLE_LEN = 200
SECURE_FORM_MAX_DOMAINS = 5
SECURE_FORM_MAX_EXTRA = 12
SECURE_FORM_MAX_LABEL_LEN = 200
SECURE_FORM_MAX_USERNAME_LEN = 256
SECURE_FORM_MAX_VALUE_BYTES = 4096
SECURE_FORM_KIND_LOGIN = "login"
SECURE_FORM_FIELD_USERNAME = "username"
SECURE_FORM_FIELD_PASSWORD = "password"
SECRET_FIELD_TEXT = "text"
SECRET_FIELD_EMAIL = "email"
SECRET_FIELD_PASSWORD = "password"
SECRET_FIELD_ONE_TIME_CODE = "one_time_code"
SECRET_FIELD_NUMBER = "number"

SECRET_FILL_FILLED = "filled"
SECRET_FILL_HOST_MISMATCH = "host_mismatch"
SECRET_FILL_INSECURE_ORIGIN = "insecure_origin"
SECRET_FILL_REF_NOT_FOUND = "ref_not_found"
SECRET_FILL_NOT_EDITABLE = "not_editable"
SECRET_FILL_NOT_PASSWORD_FIELD = "not_password_field"
SECRET_FILL_PAGE_CHANGED = "page_changed"
SECRET_FILL_VERIFY_FAILED = "verify_failed"
SECRET_FILL_HANDLE_EXPIRED = "handle_expired"
SECRET_FILL_CREDENTIAL_UNAVAILABLE = "credential_unavailable"

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_HANDLE = re.compile(r"^cred_[1-9][0-9]{0,9}$")
_HOST_LABEL = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")
_TLD_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)


@dataclass
class SecureFormExtraField:
    name: str
    type: str
    label: str = ""
    required: bool = False

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.label:
            wire["label"] = self.label
        if self.required:
            wire["required"] = True
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> SecureFormExtraField:
        required = wire.get("required", False)
        if type(required) is not bool:
            raise ValueError("required must be a boolean")
        return cls(_string(wire, "name"), _string(wire, "type"), _string(wire, "label"), required)


@dataclass
class SecureFormPrefill:
    username: str = ""

    def to_wire(self) -> dict[str, str]:
        return {"username": self.username} if self.username else {}

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> SecureFormPrefill:
        return cls(_string(wire, "username"))


@dataclass
class SecureFormPromptRequest:
    title: str
    site: str
    kind: str = ""
    domains: list[str] = field(default_factory=list)
    parts: list[str] = field(default_factory=list)
    prefill: SecureFormPrefill | None = None
    extra: list[SecureFormExtraField] = field(default_factory=list)
    allow_save: bool | None = None
    observed_origin: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"title": self.title, "site": self.site}
        if self.kind:
            wire["kind"] = self.kind
        if self.domains:
            wire["domains"] = list(self.domains)
        if self.parts:
            wire["parts"] = list(self.parts)
        if self.prefill is not None:
            wire["prefill"] = self.prefill.to_wire()
        if self.extra:
            wire["extra"] = [item.to_wire() for item in self.extra]
        if self.allow_save is not None:
            wire["allow_save"] = self.allow_save
        if self.observed_origin:
            wire["observed_origin"] = self.observed_origin
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> SecureFormPromptRequest:
        domains, parts, extra = wire.get("domains", []), wire.get("parts", []), wire.get("extra", [])
        prefill, allow_save = wire.get("prefill"), wire.get("allow_save")
        if not isinstance(domains, list) or any(not isinstance(item, str) for item in domains):
            raise ValueError("domains must be a list of strings")
        if not isinstance(parts, list) or any(not isinstance(item, str) for item in parts):
            raise ValueError("parts must be a list of strings")
        if not isinstance(extra, list) or any(not isinstance(item, Mapping) for item in extra):
            raise ValueError("extra must be a list of objects")
        if prefill is not None and not isinstance(prefill, Mapping):
            raise ValueError("prefill must be an object")
        if allow_save is not None and type(allow_save) is not bool:
            raise ValueError("allow_save must be a boolean")
        return cls(
            title=_string(wire, "title"), site=_string(wire, "site"), kind=_string(wire, "kind"),
            domains=list(domains), parts=list(parts),
            prefill=SecureFormPrefill.from_wire(prefill) if prefill is not None else None,
            extra=[SecureFormExtraField.from_wire(item) for item in extra],
            allow_save=allow_save, observed_origin=_string(wire, "observed_origin"),
        )

    def validate(self) -> None:
        self.title = self.title.strip()
        if not self.title:
            raise ValueError("title is required")
        if len(self.title) > SECURE_FORM_MAX_TITLE_LEN:
            raise ValueError(f"title exceeds {SECURE_FORM_MAX_TITLE_LEN} characters")
        if self.kind not in ("", SECURE_FORM_KIND_LOGIN):
            raise ValueError(f"unsupported kind {self.kind!r}")
        try:
            self.site = normalize_host(self.site)
            self.domains = normalize_domains(self.site, self.domains)
        except ValueError as exc:
            raise ValueError(f"site: {exc}") from exc
        check_same_site(self.site, self.domains)
        if self.kind == SECURE_FORM_KIND_LOGIN:
            if not self.parts:
                self.parts = [SECURE_FORM_FIELD_USERNAME, SECURE_FORM_FIELD_PASSWORD]
            if any(part not in (SECURE_FORM_FIELD_USERNAME, SECURE_FORM_FIELD_PASSWORD) for part in self.parts):
                invalid = next(part for part in self.parts if part not in (SECURE_FORM_FIELD_USERNAME, SECURE_FORM_FIELD_PASSWORD))
                raise ValueError(f"unsupported part {invalid!r}")
            if len(set(self.parts)) != len(self.parts):
                repeated = next(part for i, part in enumerate(self.parts) if part in self.parts[:i])
                raise ValueError(f"duplicate part {repeated!r}")
            self.parts = [part for part in (SECURE_FORM_FIELD_USERNAME, SECURE_FORM_FIELD_PASSWORD) if part in self.parts]
        else:
            if self.parts or self.prefill is not None:
                raise ValueError('parts and prefill need kind "login"')
            if not self.extra:
                raise ValueError('a form without kind "login" needs extra fields')
        if self.prefill is not None:
            self.prefill.username = self.prefill.username.strip()
            if not self.has_part(SECURE_FORM_FIELD_USERNAME):
                raise ValueError("prefill.username needs the username part")
            if len(self.prefill.username) > SECURE_FORM_MAX_USERNAME_LEN:
                raise ValueError(f"prefill.username exceeds {SECURE_FORM_MAX_USERNAME_LEN} characters")
        if len(self.extra) > SECURE_FORM_MAX_EXTRA:
            raise ValueError(f"at most {SECURE_FORM_MAX_EXTRA} extra fields")
        names = {SECURE_FORM_FIELD_USERNAME, SECURE_FORM_FIELD_PASSWORD}
        valid_types = {SECRET_FIELD_TEXT, SECRET_FIELD_EMAIL, SECRET_FIELD_PASSWORD, SECRET_FIELD_ONE_TIME_CODE, SECRET_FIELD_NUMBER}
        for index, item in enumerate(self.extra):
            item.name = item.name.strip()
            if not _NAME.fullmatch(item.name):
                raise ValueError(f"extra field {index} needs a lowercase name of letters, digits and _")
            if item.name in names:
                raise ValueError(f"duplicate or reserved field name {item.name!r}")
            names.add(item.name)
            if len(item.label) > SECURE_FORM_MAX_LABEL_LEN:
                raise ValueError(f"label of field {item.name!r} exceeds {SECURE_FORM_MAX_LABEL_LEN} characters")
            if item.type not in valid_types:
                raise ValueError(f"field {item.name!r} has unsupported type {item.type!r}")

    def has_part(self, part: str) -> bool:
        return part in self.parts

    def allows_save(self) -> bool:
        return self.kind == SECURE_FORM_KIND_LOGIN and self.has_part(SECURE_FORM_FIELD_PASSWORD) and self.allow_save is not False

    def extra_names(self) -> list[str]:
        return [item.name for item in self.extra]

    def field_names(self) -> list[str]:
        return [*self.parts, *self.extra_names()]

    def field_type(self, name: str) -> str | None:
        if name == SECURE_FORM_FIELD_USERNAME and self.has_part(name):
            return SECRET_FIELD_TEXT
        if name == SECURE_FORM_FIELD_PASSWORD and self.has_part(name):
            return SECRET_FIELD_PASSWORD
        return next((item.type for item in self.extra if item.name == name), None)

    def field_required(self, name: str) -> bool:
        if self.has_part(name):
            return True
        return next((item.required for item in self.extra if item.name == name), False)


@dataclass
class SecureFormPromptResponse:
    declined: bool = False
    handle: str = ""
    fields: list[str] = field(default_factory=list)
    username: str = ""
    saved: bool = False

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {}
        for key, value in (("declined", self.declined), ("handle", self.handle), ("username", self.username), ("saved", self.saved)):
            if value:
                wire[key] = value
        if self.fields:
            wire["fields"] = list(self.fields)
        return wire

    @classmethod
    def from_wire(cls, wire: Mapping[str, Any]) -> SecureFormPromptResponse:
        allowed = {"declined", "handle", "fields", "username", "saved"}
        if wire.keys() - allowed:
            raise ValueError("unreadable secure form response")
        declined, saved = wire.get("declined", False), wire.get("saved", False)
        fields = wire.get("fields", [])
        if type(declined) is not bool or type(saved) is not bool or not isinstance(fields, list) or any(not isinstance(x, str) for x in fields):
            raise ValueError("unreadable secure form response")
        return cls(declined, _string(wire, "handle"), list(fields), _string(wire, "username"), saved)


@dataclass
class SecretField:
    name: str
    type: str
    value: str = field(repr=False)


@dataclass
class ResolvedSecret:
    domains: list[str] = field(default_factory=list)
    fields: list[SecretField] = field(default_factory=list)
    vault_item_id: str = ""


@dataclass
class SecretFillField:
    name: str
    ref: str
    type: str
    value: str = field(repr=False)


@dataclass
class SecretFillRequest:
    domains: list[str]
    fields: list[SecretFillField]


@dataclass
class SecretFillResult:
    fields: dict[str, str] = field(default_factory=dict)


def valid_secret_handle(handle: str) -> bool:
    return bool(_HANDLE.fullmatch(handle))


def normalize_host(raw: str) -> str:
    host = raw.strip().lower()
    if not host:
        raise ValueError("host is required")
    if any(char in host for char in "/*@ \t"):
        raise ValueError("must be a host name such as accounts.google.com, without scheme, path, port wildcard or credentials")
    # Match net.SplitHostPort for conventional host:port and [IPv6]:port.
    if host.startswith("[") and "]:" in host:
        candidate, port = host[1:].rsplit("]:", 1)
        if port.isdigit():
            host = candidate
    elif host.count(":") == 1:
        candidate, port = host.rsplit(":", 1)
        if port.isdigit():
            host = candidate
    host = host.removeprefix("[").removesuffix("]").removesuffix(".")
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        pass
    if len(host.encode("utf-8")) > 253:
        raise ValueError("must be a host name such as accounts.google.com, without scheme, path, port wildcard or credentials")
    labels = host.split(".")
    last = labels[-1]
    if last.isdigit() or last.startswith("0x") or any(not _HOST_LABEL.fullmatch(label) for label in labels):
        raise ValueError("must be a host name such as accounts.google.com, without scheme, path, port wildcard or credentials")
    return host


def normalize_domains(site: str, domains: list[str]) -> list[str]:
    result = [site]
    seen = {site}
    for raw in domains:
        host = normalize_host(raw)
        if host not in seen:
            seen.add(host)
            result.append(host)
    if len(result) > SECURE_FORM_MAX_DOMAINS:
        raise ValueError(f"at most {SECURE_FORM_MAX_DOMAINS} domains")
    return result


def check_same_site(site: str, domains: list[str]) -> None:
    try:
        ipaddress.ip_address(site)
        base = ""
    except ValueError:
        extracted = _TLD_EXTRACT(site)
        base = extracted.top_domain_under_public_suffix
    for domain in domains:
        if domain == site:
            continue
        if not base or (domain != base and not domain.endswith("." + base)):
            raise ValueError(f"domain {domain} is not part of {site}")


def intersect_domains(allowed: list[str], requested: list[str]) -> list[str]:
    requested_set = set(requested)
    return [domain for domain in allowed if domain in requested_set]


def validate_secure_form_response(request: Any, response: Any) -> None:
    if not isinstance(request, Mapping):
        raise ValueError("unreadable secure form request")
    question = SecureFormPromptRequest.from_wire(request)
    if not isinstance(response, Mapping):
        raise ValueError("unreadable secure form response")
    answer = SecureFormPromptResponse.from_wire(response)
    if answer.declined:
        if answer.handle or answer.fields or answer.username or answer.saved:
            raise ValueError("a declined form carries no content")
        return
    if not valid_secret_handle(answer.handle):
        raise ValueError("invalid handle")
    if not answer.fields:
        raise ValueError("fields are required")
    allowed = set(question.field_names())
    if any(name not in allowed for name in answer.fields):
        raise ValueError("fields name a field the form does not have")
    if len(answer.username) > SECURE_FORM_MAX_USERNAME_LEN:
        raise ValueError(f"username exceeds {SECURE_FORM_MAX_USERNAME_LEN} characters")


def _string(wire: Mapping[str, Any], name: str) -> str:
    value = wire.get(name, "")
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value
