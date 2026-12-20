from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import sessionmaker

from rag_agentic.application.model_governance import (
    ModelGovernancePolicyService,
    ModelUsageReportService,
)
from rag_agentic.application.repository.model_governance import (
    SQLModelGovernancePolicyRepository,
    metadata,
)
from rag_agentic.application.repository.tenant_member import (
    SQLTenantMembershipRepository,
    metadata as membership_metadata,
    tenant_members,
)
from rag_agentic.transport.model_governance import (
    MAX_POLICY_BODY_BYTES,
    ModelGovernancePrincipal,
    create_model_governance_router,
)


class _Inventory:
    def list_for_tenant(self, _tenant_id):
        return []


def _principal(**changes):
    values = {
        "tenant_id": 17,
        "caller_tenant_id": 17,
        "user_id": "user-17",
        "is_admin": True,
    }
    values.update(changes)
    return ModelGovernancePrincipal(**values)


def _client(principal=None, *, now=None, membership=("admin", "active")):
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    metadata.create_all(engine)
    membership_metadata.create_all(engine)
    if membership is not None:
        with engine.begin() as connection:
            connection.execute(
                tenant_members.insert().values(
                    id=1,
                    user_id="user-17",
                    tenant_id=17,
                    role=membership[0],
                    status=membership[1],
                )
            )
    sessions = sessionmaker(bind=engine)
    repository = SQLModelGovernancePolicyRepository(sessionmaker(bind=engine))
    policy_service = ModelGovernancePolicyService(repository, _Inventory())
    report_service = ModelUsageReportService(
        repository,
        now=now or (lambda: datetime(2026, 12, 8, 12, tzinfo=timezone.utc)),
    )

    def current_principal():
        return principal or _principal()

    app = FastAPI()
    app.include_router(
        create_model_governance_router(
            policy_service,
            report_service,
            membership_lookup=SQLTenantMembershipRepository(sessions),
            principal_dependency=current_principal,
        ),
        prefix="/api/v1",
    )
    return TestClient(app), engine


def test_policy_routes_read_save_and_conflict_with_go_envelope():
    client, engine = _client()
    try:
        initial = client.get("/api/v1/model-governance/policy")
        assert initial.status_code == 200
        assert initial.json() == {
            "success": True,
            "data": {"tenant_id": 17, "revision": 0, "budgets": [], "prices": {}, "routes": []},
        }

        change = {
            "tenant_id": 17,
            "revision": 0,
            "budgets": [
                {
                    "scope": "tenant",
                    "target": "",
                    "period": "day",
                    "metric": "calls",
                    "limit": 40,
                    "warn_percent": 75,
                    "block": True,
                }
            ],
        }
        saved = client.put("/api/v1/model-governance/policy", json=change)
        assert saved.status_code == 200
        assert saved.json()["data"]["revision"] == 1
        assert client.put("/api/v1/model-governance/policy", json=change).status_code == 409
    finally:
        engine.dispose()


def test_policy_route_rejects_tenant_spoof_unknown_fields_trailing_json_and_oversize():
    client, engine = _client()
    try:
        spoofed = {"tenant_id": 18, "revision": 0}
        response = client.put("/api/v1/model-governance/policy", json=spoofed)
        assert response.status_code == 403
        assert response.json()["error"]["code"] == 1002

        unknown = b'{"tenant_id":17,"revision":0,"unexpected":true}'
        response = client.put(
            "/api/v1/model-governance/policy",
            content=unknown,
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 400
        assert response.json()["error"]["message"] == "invalid model policy"

        trailing = b'{"tenant_id":17,"revision":0} {}'
        assert client.put(
            "/api/v1/model-governance/policy",
            content=trailing,
            headers={"content-type": "application/json"},
        ).status_code == 400

        oversized = b" " * (MAX_POLICY_BODY_BYTES + 1)
        assert client.put(
            "/api/v1/model-governance/policy",
            content=oversized,
            headers={"content-type": "application/json"},
        ).status_code == 400
    finally:
        engine.dispose()


def test_workspace_policy_and_usage_routes_require_active_human_admin():
    principals = (
        _principal(is_admin=False),
        _principal(api_key_scoped=True),
        _principal(caller_tenant_id=18),
    )
    for principal in principals:
        client, engine = _client(principal)
        try:
            assert client.get("/api/v1/model-governance/policy").status_code == 403
            assert client.get("/api/v1/model-governance/usage").status_code == 403
            assert client.put(
                "/api/v1/model-governance/policy", json={"tenant_id": 17, "revision": 0}
            ).status_code == 403
        finally:
            engine.dispose()

    for membership in (None, ("admin", "suspended"), ("contributor", "active")):
        client, engine = _client(membership=membership)
        try:
            assert client.get("/api/v1/model-governance/policy").status_code == 403
            assert client.get("/api/v1/model-governance/usage").status_code == 403
            assert client.put(
                "/api/v1/model-governance/policy", json={"tenant_id": 17, "revision": 0}
            ).status_code == 403
        finally:
            engine.dispose()

    superuser, engine = _client(
        _principal(cross_tenant_superuser=True), membership=None
    )
    try:
        assert superuser.get("/api/v1/model-governance/policy").status_code == 200
    finally:
        engine.dispose()


def test_usage_routes_bind_query_filters_and_limit_platform_to_system_admin():
    client, engine = _client()
    try:
        response = client.get(
            "/api/v1/model-governance/usage",
            params={
                "from": "2026-12-08",
                "until": "2026-12-09",
                "group": "kind",
                "model": "m-1",
                "tenant_id": 18,
            },
        )
        assert response.status_code == 200
        data = response.json()["data"]
        assert data["tenant_id"] == 17
        assert (data["from"], data["until"]) == ("2026-12-08", "2026-12-09")
        assert data["groups"] == []
        invalid_group = client.get(
            "/api/v1/model-governance/usage", params={"group": "tenant_id"}
        )
        assert invalid_group.status_code == 400

        denied = client.get("/api/v1/system/admin/model-usage")
        assert denied.status_code == 403
        assert denied.json()["error"]["message"] == "system administrator required"
    finally:
        engine.dispose()

    system_admin, engine = _client(
        _principal(
            tenant_id=0,
            caller_tenant_id=0,
            is_admin=False,
            system_admin=True,
        )
    )
    try:
        response = system_admin.get(
            "/api/v1/system/admin/model-usage",
            params={"from": "2026-12-08", "until": "2026-12-09"},
        )
        assert response.status_code == 200
        assert response.json()["data"]["recent"] == []
        assert response.json()["data"]["balances"] == []
        assert response.json()["data"]["circuits"] == []
    finally:
        engine.dispose()

    key_admin, engine = _client(_principal(system_admin=True, api_key_scoped=True))
    try:
        response = key_admin.get("/api/v1/system/admin/model-usage")
        assert response.status_code == 403
    finally:
        engine.dispose()


def test_policy_decoder_rejects_wrong_nested_types():
    client, engine = _client()
    try:
        response = client.put(
            "/api/v1/model-governance/policy",
            json={"tenant_id": 17, "revision": 0, "budgets": [{"scope": "tenant", "block": 1}]},
        )
        assert response.status_code == 400

        overflow = client.put(
            "/api/v1/model-governance/policy",
            json={"tenant_id": 17, "revision": 1 << 63},
        )
        assert overflow.status_code == 400
    finally:
        engine.dispose()
