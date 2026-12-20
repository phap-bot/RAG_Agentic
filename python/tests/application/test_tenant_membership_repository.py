from datetime import datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.repository.tenant_member import (
    SQLTenantMembershipLookup,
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

    lookup = SQLTenantMembershipLookup(sessionmaker(bind=engine))
    try:
        assert lookup.get_membership("active-user", 7).role == "admin"
        assert lookup.get_membership("active-user", 7).status == "active"
        suspended = lookup.get_membership("suspended-user", 7)
        assert suspended is not None
        assert (suspended.role, suspended.status) == ("owner", "suspended")
        assert lookup.get_membership("deleted-user", 7) is None
        assert lookup.get_membership("unknown-user", 7) is None
        assert lookup.get_membership("active-user", 8) is None
    finally:
        engine.dispose()
