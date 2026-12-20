from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.tenant_member import (
    SQLTenantMembershipRepository,
    metadata,
    tenant_members,
)


def test_get_membership_returns_role_and_status_without_changing_lifecycle():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            tenant_members.insert().values(
                id=1,
                user_id="active-user",
                tenant_id=7,
                role="admin",
                status="active",
            )
        )
        connection.execute(
            tenant_members.insert().values(
                id=2,
                user_id="suspended-user",
                tenant_id=7,
                role="owner",
                status="suspended",
            )
        )
        connection.execute(
            tenant_members.insert().values(
                id=3,
                user_id="deleted-user",
                tenant_id=7,
                role="admin",
                status="active",
                deleted_at=datetime.now(timezone.utc),
            )
        )

    repository = SQLTenantMembershipRepository(sessionmaker(bind=engine))
    try:
        active = repository.get_membership("active-user", 7)
        assert active is not None
        assert (active.id, active.role, active.status) == (1, "admin", "active")
        suspended = repository.get_membership("suspended-user", 7)
        assert suspended is not None
        assert (suspended.role, suspended.status) == ("owner", "suspended")
        assert repository.get_membership("deleted-user", 7) is None
        assert repository.get_membership("unknown-user", 7) is None
        assert repository.get_membership("active-user", 8) is None

        by_user = repository.list_by_user("active-user")
        assert [membership.tenant_id for membership in by_user] == [7]
        assert [membership.id for membership in repository.list_by_tenant(7)] == [1, 2]
        assert repository.list_by_user("unknown-user") == []
        assert repository.list_by_tenant(8) == []
        assert repository.has_any_active_members(7)
        assert not repository.has_any_active_members(8)
    finally:
        engine.dispose()


def test_membership_lists_are_ordered_and_exclude_soft_deleted_rows():
    engine = create_engine("sqlite+pysqlite:///:memory:")
    metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(
            tenant_members.insert(),
            [
                {
                    "id": 8,
                    "user_id": "shared-user",
                    "tenant_id": 7,
                    "role": "viewer",
                    "status": "active",
                    "joined_at": datetime(2025, 1, 2, tzinfo=timezone.utc),
                    "deleted_at": None,
                },
                {
                    "id": 3,
                    "user_id": "shared-user",
                    "tenant_id": 7,
                    "role": "admin",
                    "status": "active",
                    "joined_at": datetime(2025, 1, 1, tzinfo=timezone.utc),
                    "deleted_at": None,
                },
                {
                    "id": 2,
                    "user_id": "shared-user",
                    "tenant_id": 7,
                    "role": "contributor",
                    "status": "active",
                    "joined_at": datetime(2025, 1, 1, tzinfo=timezone.utc),
                    "deleted_at": None,
                },
                {
                    "id": 4,
                    "user_id": "shared-user",
                    "tenant_id": 7,
                    "role": "owner",
                    "status": "active",
                    "joined_at": datetime(2025, 1, 1, tzinfo=timezone.utc),
                    "deleted_at": datetime.now(timezone.utc),
                },
                {
                    "id": 9,
                    "user_id": "suspended-user",
                    "tenant_id": 9,
                    "role": "owner",
                    "status": "suspended",
                    "joined_at": datetime(2025, 1, 1, tzinfo=timezone.utc),
                    "deleted_at": None,
                },
            ],
        )

    repository = SQLTenantMembershipRepository(sessionmaker(bind=engine))
    try:
        assert [
            membership.id for membership in repository.list_by_user("shared-user")
        ] == [2, 3, 8]
        assert [membership.id for membership in repository.list_by_tenant(7)] == [
            2,
            3,
            8,
        ]
        assert not repository.has_any_active_members(9)
    finally:
        engine.dispose()
