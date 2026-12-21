"""FastAPI transport for provider and built-in model catalog views."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Callable, Mapping

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.models.provider_presentation import (
    get_provider_icon_data_uri,
    get_provider_presentation,
)
from rag_agentic.models.provider_registry import (
    ProviderDefinition,
    get_provider,
    list_providers,
)
from rag_agentic.models.api import ThinkingLevelMap
from rag_agentic.models.runtime import ModelRef, ModelRuntime, ResolvedChatModel

logger = logging.getLogger(__name__)

_MODEL_TYPES = {
    "chat": "KnowledgeQA",
    "knowledgeqa": "KnowledgeQA",
    "embedding": "Embedding",
    "rerank": "Rerank",
    "vlm": "VLLM",
    "vllm": "VLLM",
    "asr": "ASR",
}
_FRONTEND_MODEL_TYPES = {
    "KnowledgeQA": "chat",
    "Embedding": "embedding",
    "Rerank": "rerank",
    "VLLM": "vllm",
    "ASR": "asr",
}


class _ModelCatalogRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def handle(request):
            try:
                return await original_handler(request)
            except HTTPException as exc:
                code = {400: 1000, 401: 1001, 403: 1002, 404: 1003}.get(
                    exc.status_code, 1007
                )
                message = (
                    exc.detail if isinstance(exc.detail, str) else "Request failed"
                )
                return _error_response(exc.status_code, code, message)
            except Exception:
                logger.exception(
                    "model catalog request failed path=%s", request.url.path
                )
                return _error_response(500, 1007, "model catalog unavailable")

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
class ModelCatalogPrincipal:
    """Trusted authorization result supplied by the embedding application."""

    can_view_integration_secrets: bool = False


def _model_type(raw: str, *, required: bool = False) -> str:
    value = raw.strip()
    if not value and not required:
        return ""
    parsed = _MODEL_TYPES.get(value.casefold())
    if parsed is None:
        raise HTTPException(status_code=400, detail="unknown model_type")
    return parsed


def _cost_payload(cost: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if cost is None:
        return None
    result = {"input": cost.get("input", 0), "output": cost.get("output", 0)}
    for key in ("cache_read", "cache_write", "currency"):
        value = cost.get(key)
        if value:
            result[key] = value
    return result


def _catalog_entry(
    provider_id: str, entry: Mapping[str, Any], runtime: ModelRuntime
) -> dict[str, Any]:
    model_id = str(entry.get("id", ""))
    raw_type = str(entry.get("type") or "")
    effective_type = raw_type or "KnowledgeQA"
    result: dict[str, Any] = {
        "id": model_id,
        "name": str(entry.get("name") or model_id),
        "type": _FRONTEND_MODEL_TYPES.get(raw_type, raw_type),
        "reasoning": bool(entry.get("reasoning", False)),
        "thinking_levels": [],
    }
    for source, target in (
        ("api", "api"),
        ("input", "input"),
        ("context_window", "context_window"),
        ("max_output_tokens", "max_output_tokens"),
        ("dimension", "dimension"),
        ("source", "source"),
    ):
        value = entry.get(source)
        if value not in (None, "", [], 0):
            result[target] = value
    cost = _cost_payload(entry.get("cost"))
    if cost is not None:
        result["cost"] = cost
    if effective_type == "KnowledgeQA":
        try:
            resolved = runtime.resolve(ModelRef(provider=provider_id, model=model_id))
        except (NotImplementedError, ValueError, KeyError):
            pass
        else:
            result["thinking_levels"] = _thinking_levels(resolved)
    return result


def _thinking_levels(resolved: ResolvedChatModel) -> list[str]:
    # The Go UI capability reports supported levels, not provider-specific values.
    return resolved.thinking_levels.supported_levels()


def _definition_thinking_levels(definition: ProviderDefinition) -> list[str]:
    return ThinkingLevelMap(definition.thinking_levels).supported_levels()


def _definition_thinking_format(definition: ProviderDefinition) -> str:
    return str(definition.openai_completions_compat.get("thinking_format") or "")


def _provider_payload(
    definition: ProviderDefinition,
    runtime: ModelRuntime,
    *,
    model_type: str = "",
    include_models: bool = True,
    include_urls: bool,
    keyword: str = "",
) -> dict[str, Any]:
    presentation = get_provider_presentation(definition.id)
    labels = dict(presentation.names) if presentation else {}
    descriptions = dict(presentation.descriptions) if presentation else {}
    model_types = list(definition.model_types)
    default_urls = {
        _FRONTEND_MODEL_TYPES.get(item, item): definition.get_default_url(item)
        for item in model_types
    }
    result: dict[str, Any] = {
        "value": definition.id,
        "label": presentation.name if presentation else definition.id,
        "icon": get_provider_icon_data_uri(definition.id),
        "description": presentation.description if presentation else "",
        "api": definition.api,
        "auth": definition.auth,
        "requiresAuth": definition.requires_auth,
        "modelTypes": [_FRONTEND_MODEL_TYPES.get(item, item) for item in model_types],
        "defaultUrls": default_urls if include_urls else None,
        "thinking": {"format": "", "levels": []},
        "order": definition.order,
    }
    if labels:
        result["labels"] = labels
    if descriptions:
        result["descriptions"] = descriptions
    if presentation and presentation.website:
        result["website"] = presentation.website
    if definition.extra_fields:
        result["extraFields"] = [_extra_field(item) for item in definition.extra_fields]
    if definition.credential_labels:
        result["credentialLabels"] = [
            _credential_label(item) for item in definition.credential_labels
        ]
    try:
        resolved = runtime.resolve(
            ModelRef(provider=definition.id, model="__vendor_default__")
        )
    except NotImplementedError:
        result["thinking"] = {
            "format": _definition_thinking_format(definition),
            "levels": _definition_thinking_levels(definition),
        }
    except (ValueError, KeyError):
        pass
    else:
        result["thinking"] = {
            "format": resolved.thinking_format,
            "levels": _thinking_levels(resolved),
        }
    if include_models:
        wanted = [model_type] if model_type else model_types
        models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for current_type in wanted:
            for entry in runtime.models_by_type(definition.id, current_type):
                model_id = str(entry.get("id", ""))
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                models.append(_catalog_entry(definition.id, entry, runtime))
        if keyword:
            needle = keyword.strip().casefold()
            models = [
                item
                for item in models
                if needle in item["id"].casefold() or needle in item["name"].casefold()
            ]
        result["models"] = models
    return result


def _extra_field(field) -> dict[str, Any]:
    result: dict[str, Any] = {
        "key": field.key,
        "label": field.label,
        "type": field.type,
        "required": field.required,
    }
    for key, value in (
        ("labels", field.labels),
        ("default", field.default),
        ("placeholder", field.placeholder),
        ("placeholders", field.placeholders),
        ("model_types", sorted(field.model_types)),
    ):
        if value:
            result[key] = dict(value) if isinstance(value, Mapping) else value
    if field.secret:
        result["secret"] = True
    if field.options:
        result["options"] = [
            {
                "label": option.label,
                "value": option.value,
                **({"labels": dict(option.labels)} if option.labels else {}),
            }
            for option in field.options
        ]
    return result


def _credential_label(label) -> dict[str, Any]:
    result: dict[str, Any] = {"label": label.label}
    for key, value in (
        ("labels", label.labels),
        ("placeholder", label.placeholder),
        ("placeholders", label.placeholders),
        ("hint", label.hint),
        ("hints", label.hints),
        ("model_types", sorted(label.model_types)),
    ):
        if value:
            result[key] = dict(value) if isinstance(value, Mapping) else value
    if label.required:
        result["required"] = True
    return result


def create_model_catalog_router(
    *,
    principal_dependency: Callable[..., ModelCatalogPrincipal],
    runtime: ModelRuntime | None = None,
) -> APIRouter:
    """Create provider list/detail routes under a host-selected API prefix."""
    catalog = runtime or ModelRuntime()
    router = APIRouter(route_class=_ModelCatalogRoute)

    @router.get("/models/providers")
    async def providers(
        principal: ModelCatalogPrincipal = Depends(principal_dependency),
        model_type: str = Query(default=""),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelCatalogPrincipal):
            raise RuntimeError("principal dependency must return ModelCatalogPrincipal")
        parsed_type = _model_type(model_type)
        definitions = list_providers()
        if parsed_type:
            definitions = tuple(
                item for item in definitions if parsed_type in item.model_types
            )
        return {
            "success": True,
            "data": [
                _provider_payload(
                    item,
                    catalog,
                    model_type=parsed_type,
                    include_urls=principal.can_view_integration_secrets,
                )
                for item in definitions
            ],
        }

    @router.get("/models/providers/{provider}")
    async def provider(
        provider: str,
        principal: ModelCatalogPrincipal = Depends(principal_dependency),
        model_type: str = Query(default=""),
        keyword: str = Query(default=""),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelCatalogPrincipal):
            raise RuntimeError("principal dependency must return ModelCatalogPrincipal")
        parsed_type = _model_type(model_type)
        definition = get_provider(provider)
        if definition is None:
            raise HTTPException(status_code=404, detail="provider not found")
        if parsed_type and parsed_type not in definition.model_types:
            raise HTTPException(
                status_code=400, detail="provider does not offer this model_type"
            )
        return {
            "success": True,
            "data": _provider_payload(
                definition,
                catalog,
                model_type=parsed_type,
                include_urls=principal.can_view_integration_secrets,
                keyword=keyword,
            ),
        }

    return router


__all__ = ["ModelCatalogPrincipal", "create_model_catalog_router"]
