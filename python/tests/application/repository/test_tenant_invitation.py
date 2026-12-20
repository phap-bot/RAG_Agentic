from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import create_engine, insert
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.tenant_invitation import (
    SQLTenantInvitationRepository,
    metadata,
    tenant_invitations,
)
from rag_agentic.application.tenant_invitation import (
    INVITATION_ACCEPTED,
    INVITATION_EXPIRED,
    INVITATION_PENDING,
    PendingInvitationExistsError,
    TenantInvitation,
    TenantInvitationNotFoundError,
)


@pytest.fixture
def repo():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    yield SQLTenantInvitationRepository(sessionmaker(engine))
    engine.dispose()


def invitation(
    invitee: str = "user-1",
    *,
    status: str = INVITATION_PENDING,
    tenant_id: int = 1,
    expires_at: datetime | None = None,
    token: str = "",
) -> TenantInvitation:
    return TenantInvitation(
        tenant_id=tenant_id,
        invitee_user_id=invitee,
        role="member",
        status=status,
        invited_by="owner-1",
        message="hello",
        expires_at=expires_at or datetime.now(timezone.utc) + timedelta(days=2),
        token=token,
    )


def test_create_defaults_and_get_filters(repo):
    row = invitation()
    row.status = ""
    repo.create(row)

    found = repo.get_by_id(row.id)
    assert found is not None
    assert found.status == INVITATION_PENDING
    assert found.created_at and found.created_at.tzinfo == timezone.utc
    assert found.expires_at.tzinfo == timezone.utc
    assert repo.get_pending_by_pair(1, "user-1").id == row.id
    assert repo.get_active_by_token("") is None
    assert repo.get_active_by_token("absent") is None


def test_pending_uniqueness_and_share_links(repo):
    repo.create(invitation())
    with pytest.raises(PendingInvitationExistsError):
        repo.create(invitation())

    first, second = invitation(""), invitation("")
    first.token, second.token = "share-a", "share-b"
    repo.create(first)
    repo.create(second)
    assert repo.get_active_by_token("share-a").id == first.id
    assert repo.get_active_by_token("share-b").id == second.id


def test_list_count_filter_order_and_page(repo):
    pending1 = invitation()
    terminal = invitation("user-1", status=INVITATION_ACCEPTED)
    pending2 = invitation("user-2", tenant_id=1)
    other_tenant = invitation("user-3", tenant_id=2)
    for row in (terminal, pending1, pending2, other_tenant):
        repo.create(row)

    assert repo.count_by_tenant_list(1, False) == 2
    assert repo.count_by_tenant_list(1, True) == 3
    assert [row.id for row in repo.list_by_tenant(1, False)] == [
        pending2.id,
        pending1.id,
    ]
    assert [row.id for row in repo.list_by_tenant_page(1, True, 1, 1)] == [pending1.id]
    assert [row.id for row in repo.list_by_invitee("user-1", True)] == [
        pending1.id,
        terminal.id,
    ]
    assert repo.count_pending_by_invitee("user-1") == 1


def test_soft_deleted_rows_are_invisible(repo):
    deleted_at = datetime.now(timezone.utc)
    with repo._sessions.begin() as session:
        session.execute(
            insert(tenant_invitations).values(
                tenant_id=1,
                invitee_user_id="gone",
                role="member",
                status=INVITATION_PENDING,
                expires_at=datetime.now(timezone.utc) + timedelta(days=1),
                deleted_at=deleted_at,
            )
        )
    assert repo.get_pending_by_pair(1, "gone") is None
    assert repo.count_by_tenant_list(1, True) == 0
    assert repo.count_pending_by_invitee("gone") == 0


def test_mark_status_is_pending_only_and_counter_is_atomic(repo):
    row = invitation("", token="share")
    repo.create(row)
    responded_at = datetime.now(timezone.utc)
    repo.mark_status_if_pending(row.id, INVITATION_ACCEPTED, responded_at)
    with pytest.raises(TenantInvitationNotFoundError):
        repo.mark_status_if_pending(row.id, INVITATION_ACCEPTED, responded_at)

    repo.increment_accepted_count(row.id)
    repo.increment_accepted_count(row.id)
    assert repo.get_by_id(row.id).accepted_count == 2
    with pytest.raises(TenantInvitationNotFoundError):
        repo.increment_accepted_count(9999)


def test_sweep_expired_is_strict_and_sets_response_time(repo):
    now = datetime.now(timezone.utc)
    expired = invitation("expired", expires_at=now - timedelta(microseconds=1))
    boundary = invitation("boundary", expires_at=now)
    for row in (expired, boundary):
        repo.create(row)

    assert repo.sweep_expired(now) == 1
    result = repo.get_by_id(expired.id)
    assert result.status == INVITATION_EXPIRED
    assert result.responded_at == now
    assert repo.get_by_id(boundary.id).status == INVITATION_PENDING
