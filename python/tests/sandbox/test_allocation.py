from __future__ import annotations

import hashlib
import struct

import pytest

from rag_agentic.sandbox.allocation import (
    DEFAULT_EMPTY_RETENTION_DAYS,
    USER_MODE_ENV_VAR,
    AllocationModeError,
    Assignment,
    AuthSource,
    DecideInput,
    FallbackReason,
    Mode,
    Owner,
    OwnerIdentityError,
    OwnerKind,
    Purpose,
    UserMachine,
    decide,
    effective_retention_days,
    eligible_for_user,
    is_canonical_uuid,
    parse_mode,
    set_user_mode_available,
    user_mode_available,
    user_mode_requested_by_env,
    validate_owner_id,
    validate_retention_days,
)


SESSION_ID = "0f8fad5b-d9cb-469f-a165-70867728950e"
WEB_OWNER = Owner(7, "u-1", OwnerKind.WEB_USER, AuthSource.WEB)
EXTERNAL_OWNER = Owner(
    7, "api_external_user:7:alice", OwnerKind.API_EXTERNAL_USER, AuthSource.API_SIGNED_TOKEN
)


def test_parse_mode():
    assert parse_mode("") == Mode.SESSION
    assert parse_mode(" session ") == Mode.SESSION
    assert parse_mode(" user ") == Mode.USER
    with pytest.raises(AllocationModeError, match="unknown mode.*machine"):
        parse_mode("machine")


@pytest.mark.parametrize(
    ("owner", "purpose", "available", "session_id", "config_mode", "mode", "reason"),
    [
        (WEB_OWNER, Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.USER, FallbackReason.NONE),
        (EXTERNAL_OWNER, Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.USER, FallbackReason.NONE),
        (Owner(7, "api_external_user:7:alice", OwnerKind.API_EXTERNAL_USER,
               AuthSource.API_DIRECT_HEADER), Purpose.CHAT, True, SESSION_ID, Mode.USER,
         Mode.USER, FallbackReason.NONE),
        (WEB_OWNER, Purpose.CHAT, True, SESSION_ID, Mode.SESSION, Mode.SESSION, FallbackReason.NONE),
        (WEB_OWNER, Purpose.MAINTENANCE, True, SESSION_ID, Mode.USER, Mode.SESSION,
         FallbackReason.MAINTENANCE_DEDICATED),
        (WEB_OWNER, Purpose.CHAT, False, SESSION_ID, Mode.USER, Mode.SESSION,
         FallbackReason.USER_MODE_UNAVAILABLE),
        (Owner(7, "api_tenant_key:7:3", OwnerKind.API_TENANT_KEY, AuthSource.API_TENANT_KEY),
         Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.SESSION, FallbackReason.SHARED_API_KEY),
        (Owner(7, "api_platform:3", OwnerKind.API_PLATFORM_KEY, AuthSource.API_PLATFORM_KEY),
         Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.SESSION, FallbackReason.SHARED_API_KEY),
        (Owner(7, "mcp:7:e", OwnerKind.MCP_ENDPOINT, AuthSource.MCP_ENDPOINT),
         Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.SESSION,
         FallbackReason.SHARED_MCP_ENDPOINT),
        (Owner(7, "embed:7:c:s", OwnerKind.EMBED), Purpose.CHAT, True, SESSION_ID,
         Mode.USER, Mode.SESSION, FallbackReason.CHANNEL_IDENTITY),
        (Owner(7, "im-owner", OwnerKind.IM), Purpose.CHAT, True, SESSION_ID,
         Mode.USER, Mode.SESSION, FallbackReason.CHANNEL_IDENTITY),
        (Owner(7), Purpose.CHAT, True, SESSION_ID, Mode.USER, Mode.SESSION,
         FallbackReason.OWNER_IDENTITY_UNVERIFIED),
        (Owner(7, "u-1", OwnerKind.WEB_USER, AuthSource.INTERNAL), Purpose.CHAT,
         True, SESSION_ID, Mode.USER, Mode.SESSION, FallbackReason.OWNER_IDENTITY_UNVERIFIED),
        (Owner(7, "u{1}", OwnerKind.WEB_USER, AuthSource.WEB), Purpose.CHAT,
         True, SESSION_ID, Mode.USER, Mode.SESSION, FallbackReason.OWNER_IDENTITY_INVALID),
        (WEB_OWNER, Purpose.CHAT, True, "abc", Mode.USER, Mode.SESSION,
         FallbackReason.SESSION_ID_NOT_UUID),
    ],
)
def test_decide_matrix(owner, purpose, available, session_id, config_mode, mode, reason):
    result = decide(DecideInput(config_mode, purpose, owner, session_id, available))
    assert result.mode == mode
    assert result.reason == reason


def test_eligible_owner_auth_whitelist():
    assert eligible_for_user(OwnerKind.WEB_USER, AuthSource.WEB)
    assert eligible_for_user(OwnerKind.API_EXTERNAL_USER, AuthSource.API_SIGNED_TOKEN)
    assert eligible_for_user(OwnerKind.API_EXTERNAL_USER, AuthSource.API_DIRECT_HEADER)
    assert not eligible_for_user(OwnerKind.WEB_USER, AuthSource.INTERNAL)
    assert not eligible_for_user(OwnerKind.API_TENANT_KEY, AuthSource.API_TENANT_KEY)
    assert not eligible_for_user(OwnerKind.UNKNOWN, AuthSource.WEB)


def test_owner_id_validation_counts_utf8_bytes_and_rejects_controls():
    validate_owner_id("🙂" * 128)  # exactly 512 UTF-8 bytes
    for invalid in (" ", "a" * 513, "a{b", "a}b", "a\x00b", "a\x1fb"):
        with pytest.raises(OwnerIdentityError):
            validate_owner_id(invalid)


def test_user_machine_digest_matches_length_prefixed_go_encoding():
    machine = UserMachine(7, "u-1", 9, "cfg")
    expected_hash = hashlib.sha256()
    for value in ("weknora-user-sandbox/v1", "weknora", "7", "u-1", "9", "cfg"):
        encoded = value.encode()
        expected_hash.update(struct.pack(">Q", len(encoded)))
        expected_hash.update(encoded)
    assert machine.digest("weknora") == expected_hash.hexdigest()
    assert machine.digest("weknora") != machine.digest("other")
    assert UserMachine(7, "ab", 9, "c").digest("n") != UserMachine(7, "a", 9, "bc").digest("n")


@pytest.mark.parametrize(
    "machine",
    [
        UserMachine(owner_id="u", config_tenant_id=9, config_id="c"),
        UserMachine(owner_tenant_id=7, config_tenant_id=9, config_id="c"),
        UserMachine(owner_tenant_id=7, owner_id="u", config_id="c"),
        UserMachine(owner_tenant_id=7, owner_id="u", config_tenant_id=9),
    ],
)
def test_user_machine_validation_requires_complete_address(machine):
    with pytest.raises(ValueError):
        machine.validate()


def test_assignment_mode_and_layout_follow_machine_presence():
    session = Assignment(SESSION_ID, 9, "cfg")
    assert session.mode == Mode.SESSION
    assert not session.is_user
    assert session.layout().root == "/workspace"

    name = hashlib.sha256(SESSION_ID.encode()).hexdigest()[:12]
    user = Assignment(
        SESSION_ID, 9, "cfg", UserMachine(7, "u-1", 9, "cfg")
    )
    layout = user.layout()
    assert user.mode == Mode.USER
    assert user.is_user
    assert layout.origin == "remote_shared"
    assert layout.root == f"/workspace/sessions/{name}"
    assert layout.git_dir == f"/var/lib/weknora/sessions/{name}.git"
    assert layout.browser_root == f"/var/lib/weknora/sessions/{SESSION_ID}.browser"
    assert user.released is False
    assert Assignment(SESSION_ID, 9, "cfg", released_at=object()).released


def test_user_assignment_requires_canonical_session_uuid_for_layout():
    user = Assignment("not-uuid", 9, "cfg", UserMachine(7, "u", 9, "cfg"))
    with pytest.raises(ValueError, match="not a canonical UUID"):
        user.layout()


def test_retention_defaults_and_validation():
    assert effective_retention_days(0) == DEFAULT_EMPTY_RETENTION_DAYS == 7
    assert effective_retention_days(-1) == DEFAULT_EMPTY_RETENTION_DAYS
    assert effective_retention_days(30) == 30
    validate_retention_days(0)
    validate_retention_days(90)
    with pytest.raises(ValueError):
        validate_retention_days(-1)
    with pytest.raises(ValueError):
        validate_retention_days(91)


def test_user_mode_environment_and_deployment_gate():
    assert not user_mode_requested_by_env({})
    for value in ("1", " true ", "ON", "Enabled"):
        assert user_mode_requested_by_env({USER_MODE_ENV_VAR: value})
    assert not user_mode_requested_by_env({USER_MODE_ENV_VAR: "yes"})

    set_user_mode_available(False)
    assert not user_mode_available()
    set_user_mode_available(True)
    assert user_mode_available()
    set_user_mode_available(False)


def test_canonical_uuid_requires_lowercase_canonical_form():
    assert is_canonical_uuid(SESSION_ID)
    assert not is_canonical_uuid(SESSION_ID.upper())
    assert not is_canonical_uuid("{}" + SESSION_ID)
