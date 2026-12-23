"""Pure domain rules for session and shared-user sandbox allocation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import os
import struct
from threading import Event
import unicodedata
import uuid


class Mode(str, Enum):
    SESSION = "session"
    USER = "user"


class Purpose(str, Enum):
    CHAT = "chat"
    MAINTENANCE = "maintenance"


class FallbackReason(str, Enum):
    NONE = ""
    MAINTENANCE_DEDICATED = "MAINTENANCE_DEDICATED"
    USER_MODE_UNAVAILABLE = "USER_MODE_UNAVAILABLE"
    OWNER_IDENTITY_INVALID = "OWNER_IDENTITY_INVALID"
    SHARED_API_KEY = "SHARED_API_KEY"
    SHARED_MCP_ENDPOINT = "SHARED_MCP_ENDPOINT"
    CHANNEL_IDENTITY = "CHANNEL_IDENTITY_NOT_SUPPORTED"
    OWNER_IDENTITY_UNVERIFIED = "OWNER_IDENTITY_UNVERIFIED"
    SESSION_ID_NOT_UUID = "SESSION_ID_NOT_UUID"
    LEGACY_SESSION_SANDBOX = "LEGACY_SESSION_SANDBOX"


class OwnerKind(str, Enum):
    UNKNOWN = ""
    WEB_USER = "web_user"
    API_EXTERNAL_USER = "api_external_user"
    API_TENANT_KEY = "api_tenant_key"
    API_PLATFORM_KEY = "api_platform_key"
    MCP_ENDPOINT = "mcp_endpoint"
    EMBED = "embed"
    IM = "im"


class AuthSource(str, Enum):
    UNKNOWN = "unknown"
    WEB = "web"
    API_DIRECT_HEADER = "api_direct_header"
    API_SIGNED_TOKEN = "api_signed_token"
    API_TENANT_KEY = "api_tenant_key"
    API_PLATFORM_KEY = "api_platform_key"
    MCP_ENDPOINT = "mcp_endpoint"
    EMBED = "embed"
    IM = "im"
    INTERNAL = "internal"


MAX_OWNER_ID_LENGTH = 512
DEFAULT_EMPTY_RETENTION_DAYS = 7
MAX_EMPTY_RETENTION_DAYS = 90
USER_MODE_ENV_VAR = "WEKNORA_SANDBOX_USER_ALLOCATION"


class AllocationModeError(ValueError):
    pass


class OwnerIdentityError(ValueError):
    pass


def parse_mode(raw: str) -> Mode:
    normalized = raw.strip()
    if normalized in {"", Mode.SESSION.value}:
        return Mode.SESSION
    if normalized == Mode.USER.value:
        return Mode.USER
    raise AllocationModeError(f"allocation: unknown mode {raw!r}")


@dataclass(frozen=True, slots=True)
class Owner:
    tenant_id: int = 0
    id: str = ""
    kind: OwnerKind = OwnerKind.UNKNOWN
    source: AuthSource = AuthSource.UNKNOWN


def validate_owner_id(owner_id: str) -> None:
    if not owner_id.strip():
        raise OwnerIdentityError("allocation: owner id is empty")
    if len(owner_id.encode("utf-8")) > MAX_OWNER_ID_LENGTH:
        raise OwnerIdentityError("allocation: owner id is too long")
    if "{" in owner_id or "}" in owner_id:
        raise OwnerIdentityError("allocation: owner id must not contain braces")
    if any(unicodedata.category(char) == "Cc" for char in owner_id):
        raise OwnerIdentityError("allocation: owner id must not contain control characters")


def eligible_for_user(kind: OwnerKind, source: AuthSource) -> bool:
    if kind == OwnerKind.WEB_USER:
        return source == AuthSource.WEB
    if kind == OwnerKind.API_EXTERNAL_USER:
        return source in {AuthSource.API_DIRECT_HEADER, AuthSource.API_SIGNED_TOKEN}
    return False


@dataclass(frozen=True, slots=True)
class DecideInput:
    config_mode: Mode = Mode.SESSION
    purpose: Purpose = Purpose.CHAT
    owner: Owner = field(default_factory=Owner)
    session_id: str = ""
    user_mode_available: bool = False


@dataclass(frozen=True, slots=True)
class Decision:
    mode: Mode
    reason: FallbackReason = FallbackReason.NONE


def decide(value: DecideInput) -> Decision:
    def session(reason: FallbackReason) -> Decision:
        return Decision(Mode.SESSION, reason)

    if value.purpose == Purpose.MAINTENANCE:
        return session(FallbackReason.MAINTENANCE_DEDICATED)
    if value.config_mode != Mode.USER:
        return session(FallbackReason.NONE)
    if not value.user_mode_available:
        return session(FallbackReason.USER_MODE_UNAVAILABLE)
    if not value.owner.id.strip():
        return session(FallbackReason.OWNER_IDENTITY_UNVERIFIED)
    try:
        validate_owner_id(value.owner.id)
    except OwnerIdentityError:
        return session(FallbackReason.OWNER_IDENTITY_INVALID)
    if eligible_for_user(value.owner.kind, value.owner.source):
        if not is_canonical_uuid(value.session_id):
            return session(FallbackReason.SESSION_ID_NOT_UUID)
        return Decision(Mode.USER)
    if value.owner.kind in {OwnerKind.API_TENANT_KEY, OwnerKind.API_PLATFORM_KEY}:
        return session(FallbackReason.SHARED_API_KEY)
    if value.owner.kind == OwnerKind.MCP_ENDPOINT:
        return session(FallbackReason.SHARED_MCP_ENDPOINT)
    if value.owner.kind in {OwnerKind.EMBED, OwnerKind.IM}:
        return session(FallbackReason.CHANNEL_IDENTITY)
    return session(FallbackReason.OWNER_IDENTITY_UNVERIFIED)


def is_canonical_uuid(value: str) -> bool:
    try:
        return str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        return False


@dataclass(frozen=True, slots=True)
class UserMachine:
    owner_tenant_id: int = 0
    owner_id: str = ""
    config_tenant_id: int = 0
    config_id: str = ""

    def validate(self) -> None:
        if self.owner_tenant_id == 0:
            raise ValueError("allocation: user machine requires an owner tenant")
        validate_owner_id(self.owner_id)
        if self.config_tenant_id == 0:
            raise ValueError("allocation: user machine requires a resolved config tenant")
        if not self.config_id.strip():
            raise ValueError("allocation: user machine requires a config id")

    def digest(self, namespace: str) -> str:
        digest = hashlib.sha256()
        fields = (
            "weknora-user-sandbox/v1",
            namespace,
            str(self.owner_tenant_id),
            self.owner_id,
            str(self.config_tenant_id),
            self.config_id,
        )
        for field_value in fields:
            encoded = field_value.encode("utf-8")
            digest.update(struct.pack(">Q", len(encoded)))
            digest.update(encoded)
        return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class AllocationLayout:
    origin: str
    root: str
    write_roots: tuple[str, ...]
    read_roots: tuple[str, ...]
    input_dir: str
    output_dir: str
    hint: str
    git_dir: str
    browser_root: str
    work_dir_roots: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Assignment:
    session_id: str
    config_tenant_id: int
    config_id: str
    machine: UserMachine = field(default_factory=UserMachine)
    released_at: object | None = None

    @property
    def released(self) -> bool:
        return self.released_at is not None

    @property
    def mode(self) -> Mode:
        return Mode.USER if self.machine != UserMachine() else Mode.SESSION

    @property
    def is_user(self) -> bool:
        return self.mode == Mode.USER

    def layout(self) -> AllocationLayout:
        if not self.is_user:
            return AllocationLayout(
                origin="remote",
                root="/workspace",
                write_roots=("/workspace", "/workspace/output"),
                read_roots=("/workspace/output", "/workspace/input", "/workspace"),
                input_dir="/workspace/input",
                output_dir="/workspace/output",
                hint="/workspace",
                git_dir="/var/lib/weknora/workspace.git",
                browser_root="/var/lib/weknora/browser/session",
            )
        if not is_canonical_uuid(self.session_id):
            raise ValueError(f"workspace: session id {self.session_id!r} is not a canonical UUID")
        name = hashlib.sha256(self.session_id.encode("utf-8")).hexdigest()[:12]
        root = f"/workspace/sessions/{name}"
        return AllocationLayout(
            origin="remote_shared",
            root=root,
            write_roots=("/workspace", "/workspace/output"),
            read_roots=(
                f"{root}/output",
                f"{root}/input",
                root,
                "/opt/weknora/tenant/skills",
            ),
            input_dir=f"{root}/input",
            output_dir=f"{root}/output",
            hint=root,
            git_dir=f"/var/lib/weknora/sessions/{name}.git",
            browser_root=f"/var/lib/weknora/sessions/{self.session_id}.browser",
        )


def effective_retention_days(stored: int) -> int:
    return DEFAULT_EMPTY_RETENTION_DAYS if stored <= 0 else stored


def validate_retention_days(stored: int) -> None:
    if stored < 0 or stored > MAX_EMPTY_RETENTION_DAYS:
        raise ValueError(
            "user_sandbox_empty_retention_days must be between 1 and 90, or 0 for the default of 7"
        )


def user_mode_requested_by_env(environ: dict[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(USER_MODE_ENV_VAR, "").strip().lower() in {"1", "true", "on", "enabled"}


_user_mode_available = Event()


def set_user_mode_available(available: bool) -> None:
    if available:
        _user_mode_available.set()
    else:
        _user_mode_available.clear()


def user_mode_available() -> bool:
    return _user_mode_available.is_set()


__all__ = [
    "AllocationLayout",
    "AllocationModeError",
    "Assignment",
    "AuthSource",
    "DecideInput",
    "Decision",
    "FallbackReason",
    "MAX_EMPTY_RETENTION_DAYS",
    "MAX_OWNER_ID_LENGTH",
    "Mode",
    "Owner",
    "OwnerIdentityError",
    "OwnerKind",
    "Purpose",
    "UserMachine",
    "DEFAULT_EMPTY_RETENTION_DAYS",
    "USER_MODE_ENV_VAR",
    "decide",
    "effective_retention_days",
    "eligible_for_user",
    "is_canonical_uuid",
    "parse_mode",
    "set_user_mode_available",
    "user_mode_available",
    "user_mode_requested_by_env",
    "validate_owner_id",
    "validate_retention_days",
]
