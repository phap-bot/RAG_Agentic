"""FastAPI adapters for workspace model policy and usage reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from typing import Any, Callable, Mapping

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.application.model_governance import (
    Budget,
    InvalidModelGovernanceFilterError,
    InvalidModelPolicyError,
    ModelGovernancePolicy,
    ModelGovernancePolicyService,
    ModelPolicyRevisionConflictError,
    ModelUsageFilter,
    ModelUsageReport,
    ModelUsageReportService,
    Price,
    Route,
)
from rag_agentic.application.tenant_membership import TenantMembershipRepository

logger = logging.getLogger(__name__)
MAX_POLICY_BODY_BYTES = 512 * 1024


class _ModelGovernanceRoute(APIRoute):
    """Translate failures to the Go API error envelope."""

    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request: Request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                code = {400: 1000, 401: 1001, 403: 1002, 404: 1003, 409: 1005}.get(
                    exc.status_code, 1007
                )
                message = exc.detail if isinstance(exc.detail, str) else "Request failed"
                return _error_response(exc.status_code, code, message)
            except Exception:
                logger.exception("model governance request failed path=%s", request.url.path)
                return _error_response(500, 1007, "model governance unavailable")

        return handle


def _error_response(status_code: int, code: int, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "error": {"code": code, "message": message, "details": None},
        },
    )


@dataclass(frozen=True, slots=True)
class ModelGovernancePrincipal:
    """Trusted request identity and membership state supplied by host auth."""

    tenant_id: int
    caller_tenant_id: int
    user_id: str
    is_admin: bool
    system_admin: bool = False
    api_key_scoped: bool = False
    cross_tenant_superuser: bool = False


def _workspace_tenant(
    principal: ModelGovernancePrincipal,
    membership_lookup: TenantMembershipRepository,
) -> int:
    if (
        principal.api_key_scoped
        or principal.tenant_id <= 0
        or principal.caller_tenant_id != principal.tenant_id
        or not principal.is_admin
    ):
        raise HTTPException(status_code=403, detail="workspace administrator required")
    if not principal.cross_tenant_superuser:
        try:
            membership = membership_lookup.get_membership(
                principal.user_id, principal.tenant_id
            )
        except Exception:
            raise HTTPException(
                status_code=403, detail="active workspace administrator required"
            ) from None
        if (
            membership is None
            or membership.status != "active"
            or membership.role not in {"admin", "owner"}
        ):
            raise HTTPException(
                status_code=403, detail="active workspace administrator required"
            )
    return principal.tenant_id


async def _read_policy_body(request: Request) -> dict[str, Any]:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_POLICY_BODY_BYTES:
            raise HTTPException(status_code=400, detail="invalid model policy")
        body.extend(chunk)
    try:
        value = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        raise HTTPException(status_code=400, detail="invalid model policy") from None
    if not isinstance(value, dict):
        raise HTTPException(status_code=400, detail="invalid model policy")
    return value


def _object(value: Any, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict) or value.keys() - fields:
        raise ValueError(f"invalid {label}")
    return value


def _string(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"invalid {label}")
    return value


def _integer(
    value: Any,
    label: str,
    *,
    minimum: int = -(1 << 63),
    maximum: int = (1 << 63) - 1,
) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {label}")
    return value


def _number(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"invalid {label}")
    return float(value)


def _decode_policy(value: Mapping[str, Any]) -> ModelGovernancePolicy:
    root = _object(value, {"tenant_id", "revision", "budgets", "prices", "routes"}, "policy")
    budgets_value = root.get("budgets", [])
    prices_value = root.get("prices", {})
    routes_value = root.get("routes", [])
    if not isinstance(budgets_value, list) or not isinstance(prices_value, dict) or not isinstance(routes_value, list):
        raise ValueError("invalid model policy")

    budgets = []
    for item in budgets_value:
        row = _object(
            item,
            {"scope", "target", "period", "metric", "limit", "warn_percent", "block"},
            "budget",
        )
        if type(row.get("block", False)) is not bool:
            raise ValueError("invalid budget")
        budgets.append(
            Budget(
                scope=_string(row.get("scope", ""), "budget scope"),
                target=_string(row.get("target", ""), "budget target"),
                period=_string(row.get("period", ""), "budget period"),
                metric=_string(row.get("metric", ""), "budget metric"),
                limit=_integer(row.get("limit", 0), "budget limit"),
                warn_percent=_integer(row.get("warn_percent", 0), "budget warning percent"),
                block=row.get("block", False),
            )
        )

    prices = {}
    for model_id, item in prices_value.items():
        row = _object(
            item,
            {"currency", "input", "output", "cache_read", "cache_write", "per_call"},
            "price",
        )
        prices[_string(model_id, "price model id")] = Price(
            currency=_string(row.get("currency", ""), "price currency"),
            input=_number(row.get("input", 0), "input price"),
            output=_number(row.get("output", 0), "output price"),
            cache_read=_number(row.get("cache_read", 0), "cache read price"),
            cache_write=_number(row.get("cache_write", 0), "cache write price"),
            per_call=_number(row.get("per_call", 0), "per-call price"),
        )

    routes = []
    for item in routes_value:
        row = _object(item, {"primary", "backups", "threshold", "cooldown", "timeout"}, "route")
        backups = row.get("backups", [])
        if not isinstance(backups, list):
            raise ValueError("invalid route backups")
        routes.append(
            Route(
                primary=_string(row.get("primary", ""), "route primary"),
                backups=tuple(_string(model_id, "route backup") for model_id in backups),
                threshold=_integer(row.get("threshold", 0), "route threshold"),
                cooldown=_integer(row.get("cooldown", 0), "route cooldown"),
                timeout=_integer(row.get("timeout", 0), "route timeout"),
            )
        )

    return ModelGovernancePolicy(
        tenant_id=_integer(
            root.get("tenant_id", 0),
            "tenant id",
            minimum=0,
            maximum=(1 << 64) - 1,
        ),
        revision=_integer(root.get("revision", 0), "revision"),
        budgets=tuple(budgets),
        prices=prices,
        routes=tuple(routes),
    )


def _report_payload(report: ModelUsageReport) -> dict[str, Any]:
    balances = []
    for balance in report.balances:
        balances.append({**balance.budget.to_dict(), "used": balance.used, "alert": balance.alert})
    return {
        "tenant_id": report.tenant_id,
        "from": report.from_day,
        "until": report.until_day,
        "groups": [asdict(item) for item in report.groups],
        "daily": [asdict(item) for item in report.daily],
        "recent": [dict(item) for item in report.recent],
        "balances": balances,
        "circuits": [dict(item) for item in report.circuits],
    }


def create_model_governance_router(
    policy_service: ModelGovernancePolicyService,
    report_service: ModelUsageReportService,
    *,
    membership_lookup: TenantMembershipRepository,
    principal_dependency: Callable[..., ModelGovernancePrincipal],
) -> APIRouter:
    """Create workspace policy and usage routes under a host-selected prefix."""
    router = APIRouter(route_class=_ModelGovernanceRoute)

    @router.get("/model-governance/policy")
    async def read_policy(
        principal: ModelGovernancePrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelGovernancePrincipal):
            raise RuntimeError("principal dependency must return ModelGovernancePrincipal")
        tenant_id = _workspace_tenant(principal, membership_lookup)
        try:
            policy = policy_service.policy(tenant_id)
        except Exception as exc:
            raise HTTPException(status_code=500, detail="model governance unavailable") from exc
        return {"success": True, "data": policy.to_dict()}

    @router.put("/model-governance/policy")
    async def save_policy(
        request: Request,
        principal: ModelGovernancePrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelGovernancePrincipal):
            raise RuntimeError("principal dependency must return ModelGovernancePrincipal")
        tenant_id = _workspace_tenant(principal, membership_lookup)
        try:
            policy = _decode_policy(await _read_policy_body(request))
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid model policy") from None
        if policy.tenant_id != tenant_id:
            raise HTTPException(status_code=403, detail="workspace changed")
        try:
            saved = policy_service.save(policy)
        except ModelPolicyRevisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except InvalidModelPolicyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="model governance unavailable") from exc
        return {"success": True, "data": saved.to_dict()}

    @router.get("/model-governance/usage")
    async def usage_report(
        principal: ModelGovernancePrincipal = Depends(principal_dependency),
        from_day: str = Query(default="", alias="from"),
        until_day: str = Query(default="", alias="until"),
        group: str = "",
        model: str = "",
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelGovernancePrincipal):
            raise RuntimeError("principal dependency must return ModelGovernancePrincipal")
        tenant_id = _workspace_tenant(principal, membership_lookup)
        try:
            report = report_service.usage(
                tenant_id,
                ModelUsageFilter(from_day, until_day, group, model),
            )
        except InvalidModelGovernanceFilterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="model governance unavailable") from exc
        return {"success": True, "data": _report_payload(report)}

    @router.get("/system/admin/model-usage")
    async def platform_usage_report(
        principal: ModelGovernancePrincipal = Depends(principal_dependency),
        from_day: str = Query(default="", alias="from"),
        until_day: str = Query(default="", alias="until"),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelGovernancePrincipal):
            raise RuntimeError("principal dependency must return ModelGovernancePrincipal")
        if principal.api_key_scoped or not principal.system_admin:
            raise HTTPException(status_code=403, detail="system administrator required")
        try:
            report = report_service.platform(ModelUsageFilter(from_day, until_day))
        except InvalidModelGovernanceFilterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="model governance unavailable") from exc
        return {"success": True, "data": _report_payload(report)}

    return router


__all__ = ["ModelGovernancePrincipal", "create_model_governance_router"]
