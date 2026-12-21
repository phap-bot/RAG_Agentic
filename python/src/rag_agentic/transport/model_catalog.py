"""FastAPI transport for provider and built-in model catalog views."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatchcase
import logging
from typing import Any, Callable, Mapping

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.routing import APIRoute
from starlette.responses import JSONResponse

from rag_agentic.models.endpoint import Endpoint
from rag_agentic.models.provider_presentation import (
    get_provider_icon_data_uri,
    get_provider_presentation,
)
from rag_agentic.models.provider_registry import (
    EndpointRequest,
    ProviderDefinition,
    detect_provider,
    get_provider,
    list_providers,
)
from rag_agentic.models.api import API, ThinkingLevelMap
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
_PREVIEW_CREDENTIAL = "model-catalog-preview"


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
            except ValueError as exc:
                return _error_response(400, 1000, str(exc))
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
            resolved = runtime.resolve(
                ModelRef(
                    provider=provider_id,
                    model=model_id,
                    api_key=_PREVIEW_CREDENTIAL,
                    app_id=_PREVIEW_CREDENTIAL,
                    app_secret=_PREVIEW_CREDENTIAL,
                )
            )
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
        _FRONTEND_MODEL_TYPES.get(item, item): runtime.default_base_url(
            definition.id, item
        )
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
            ModelRef(
                provider=definition.id,
                model="__vendor_default__",
                api_key=_PREVIEW_CREDENTIAL,
                app_id=_PREVIEW_CREDENTIAL,
                app_secret=_PREVIEW_CREDENTIAL,
            )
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


def _resolve_model_type(raw: str) -> str:
    """Go's resolve route treats an invalid model_type as the chat default."""
    return _MODEL_TYPES.get(raw.strip().casefold(), "KnowledgeQA")


def _find_model_spec(
    runtime: ModelRuntime, provider_id: str, model_name: str, model_type: str
) -> dict[str, Any] | None:
    needle = model_name.strip().casefold()
    if not needle:
        return None
    entries = []
    for item in runtime.models(provider_id):
        item_type = str(item.get("type") or "KnowledgeQA")
        if model_type in ("VLLM", "KnowledgeQA"):
            matches_type = item_type == "KnowledgeQA"
        else:
            matches_type = item_type == model_type
        if matches_type:
            entries.append(item)
    for item in entries:
        if str(item.get("id", "")).casefold() == needle:
            return item
    for item in entries:
        if any(str(alias).casefold() == needle for alias in item.get("aliases", [])):
            return item
    patterns = [
        item
        for item in entries
        if isinstance(item.get("match"), str)
        and fnmatchcase(needle, str(item["match"]).casefold())
    ]
    if patterns:
        return max(patterns, key=lambda item: len(str(item["match"]).split("*", 1)[0]))
    return None


def _model_spec_payload(
    entry: Mapping[str, Any] | None,
    *,
    model_name: str,
    model_type: str,
    override: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if entry is None:
        result: dict[str, Any] = {
            "id": model_name,
            "type": "KnowledgeQA"
            if model_type in ("KnowledgeQA", "VLLM")
            else model_type,
            "reasoning": False,
        }
    else:
        allowed = {
            "id",
            "name",
            "type",
            "api",
            "aliases",
            "match",
            "reasoning",
            "input",
            "context_window",
            "max_output_tokens",
            "cost",
            "thinking_levels",
            "compat",
            "alternate_compat",
            "dimension",
            "deprecated",
            "source",
        }
        result = {key: value for key, value in entry.items() if key in allowed}
        result["reasoning"] = bool(result.get("reasoning", False))
    if override:
        api = override.get("api")
        if isinstance(api, str) and api:
            result["api"] = api
        reasoning = override.get("reasoning")
        if type(reasoning) is bool:
            result["reasoning"] = reasoning
        input_types = override.get("input")
        if isinstance(input_types, list) and input_types:
            result["input"] = input_types
        for key in ("context_window", "max_output_tokens"):
            value = override.get(key)
            if type(value) is int and value > 0:
                result[key] = value
    return result


def _decode_resolve_body(body: Any) -> tuple[dict[str, str], Mapping[str, Any] | None]:
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="invalid resolve request")
    values: dict[str, str] = {}
    override: Mapping[str, Any] | None = None
    for key, value in body.items():
        if key == "spec":
            if value is None:
                continue
            if not isinstance(value, dict):
                raise HTTPException(status_code=400, detail="invalid model spec")
            if (
                "api" in value
                and value["api"] is not None
                and not isinstance(value["api"], str)
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            if (
                "reasoning" in value
                and value["reasoning"] is not None
                and type(value["reasoning"]) is not bool
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            if (
                "input" in value
                and value["input"] is not None
                and (
                    not isinstance(value["input"], list)
                    or any(not isinstance(item, str) for item in value["input"])
                )
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            for integer_field in ("context_window", "max_output_tokens"):
                if (
                    integer_field in value
                    and value[integer_field] is not None
                    and type(value[integer_field]) is not int
                ):
                    raise HTTPException(status_code=400, detail="invalid model spec")
            if "thinking_levels" in value and (
                value["thinking_levels"] is not None
                and not isinstance(value["thinking_levels"], dict)
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            if (
                "thinking_levels" in value
                and isinstance(value["thinking_levels"], dict)
                and (
                    any(
                        item is not None and not isinstance(item, str)
                        for item in value["thinking_levels"].values()
                    )
                )
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            if (
                "compat" in value
                and value["compat"] is not None
                and not isinstance(value["compat"], dict)
            ):
                raise HTTPException(status_code=400, detail="invalid model spec")
            override = value
        elif isinstance(value, str):
            values[key] = value
        elif value is None:
            values[key] = ""
        else:
            raise HTTPException(status_code=400, detail=f"invalid resolve field: {key}")
    return values, override


def _model_payload(spec: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(spec)
    if not result.get("id"):
        result["id"] = ""
    return result


def _resolved_payload(
    runtime: ModelRuntime,
    *,
    provider_id: str,
    model_name: str,
    base_url: str,
    model_type: str,
    extra: Mapping[str, str],
    override: Mapping[str, Any] | None,
    include_endpoint: bool,
) -> dict[str, Any]:
    provider_id = provider_id.strip().lower() or detect_provider(base_url)
    definition = get_provider(provider_id) or get_provider("generic")
    if definition is None:
        raise ValueError("catalog: no vendors registered")
    provider_id = definition.id
    spec_entry = _find_model_spec(runtime, provider_id, model_name, model_type)
    spec = _model_spec_payload(
        spec_entry,
        model_name=model_name,
        model_type=model_type,
        override=override,
    )
    if not spec.get("api"):
        spec["api"] = definition.api
    configured_url = base_url.strip().rstrip("/") or runtime.default_base_url(
        provider_id, model_type
    )
    api_name = str((override or {}).get("api") or spec.get("api") or definition.api)
    if model_type in ("KnowledgeQA", "VLLM") and extra.get("api"):
        api_name = extra["api"]
    remote_model = extra.get("remote_model_name", "").strip() or model_name
    model_input = tuple(spec.get("input") or ())
    reasoning = bool(spec.get("reasoning", False))
    context_window = int(spec.get("context_window") or 0)
    max_output_tokens = int(spec.get("max_output_tokens") or 0)
    cataloged = spec_entry is not None
    thinking_levels: list[str] = []
    thinking_format = ""
    max_tokens_field = ""
    embedding_api = ""
    resolved_url = configured_url

    # The Python runtime owns protocol-specific resolution where that provider
    # boundary has been transferred. Known Go-only providers still return the
    # credential-free catalog facts until their protocol unit is ported.
    ref = ModelRef(
        provider=provider_id,
        model=model_name,
        base_url=base_url,
        api_key=_PREVIEW_CREDENTIAL,
        model_type=model_type,
        extra=extra,
        override=override,
        app_id=_PREVIEW_CREDENTIAL,
        app_secret=_PREVIEW_CREDENTIAL,
    )
    resolved_chat: ResolvedChatModel | None = None
    if model_type in ("KnowledgeQA", "VLLM"):
        try:
            resolved_chat = runtime.resolve(ref)
        except NotImplementedError:
            pass
        if resolved_chat is not None:
            provider_id = resolved_chat.provider
            api_name = str(resolved_chat.protocol)
            remote_model = resolved_chat.model
            resolved_url = resolved_chat.base_url
            cataloged = resolved_chat.cataloged
            spec["id"] = str((spec_entry or {}).get("id") or model_name)
            spec["reasoning"] = resolved_chat.reasoning
            if resolved_chat.input:
                spec["input"] = list(resolved_chat.input)
            if resolved_chat.context_window > 0:
                spec["context_window"] = resolved_chat.context_window
            if resolved_chat.max_output_tokens > 0:
                spec["max_output_tokens"] = resolved_chat.max_output_tokens
            thinking_levels = _thinking_levels(resolved_chat)
            thinking_format = resolved_chat.thinking_format
            max_tokens_field = resolved_chat.max_tokens_field
            reasoning = resolved_chat.reasoning
            model_input = resolved_chat.input
            context_window = resolved_chat.context_window
            max_output_tokens = resolved_chat.max_output_tokens
        if resolved_chat is None and not API(api_name).known():
            raise ValueError(
                f"catalog: unknown api {api_name!r} for provider {provider_id}"
            )
    elif model_type == "Embedding":
        try:
            resolved = runtime.resolve_embedding(ref)
        except NotImplementedError:
            pass
        else:
            provider_id, remote_model, resolved_url = (
                resolved.provider,
                resolved.remote_model,
                resolved.base_url,
            )
            cataloged = resolved.cataloged
            embedding_api = str(resolved.protocol)
    elif model_type == "Rerank":
        try:
            resolved = runtime.resolve_rerank(ref)
        except NotImplementedError:
            pass
        else:
            provider_id, remote_model, resolved_url = (
                resolved.provider,
                resolved.remote_model,
                resolved.base_url,
            )
            cataloged = resolved.cataloged
    elif model_type == "ASR":
        try:
            resolved = runtime.resolve_transcription(ref)
        except NotImplementedError:
            pass
        else:
            provider_id, remote_model, resolved_url = (
                resolved.provider,
                resolved.remote_model,
                resolved.base_url,
            )
            cataloged = resolved.cataloged

    capabilities = {
        "provider": provider_id,
        "api": api_name,
        "cataloged": cataloged,
        "reasoning": reasoning,
        "thinking_levels": thinking_levels,
        "thinking_format": thinking_format,
    }
    if model_input:
        capabilities["input"] = list(model_input)
    if context_window:
        capabilities["context_window"] = context_window
    if max_output_tokens:
        capabilities["max_output_tokens"] = max_output_tokens
    if max_tokens_field:
        capabilities["max_tokens_field"] = max_tokens_field
    data: dict[str, Any] = {
        "provider": provider_id,
        "api": api_name,
        "remote_model": remote_model,
        "cataloged": cataloged,
        "model": _model_payload(spec),
        "capabilities": capabilities,
    }
    if include_endpoint:
        data["base_url"] = resolved_url
        definition = get_provider(provider_id)
        if definition is not None:
            route = definition.route_endpoint(
                EndpointRequest(
                    base_url=resolved_url,
                    model=remote_model,
                    model_type=model_type,
                    api=api_name,
                    embedding_api=embedding_api,
                    extra=extra,
                )
            )
            if route is not None:
                data["url"] = Endpoint(url=route.url, query=route.query).resolve("")
    return data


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

    @router.get("/models/catalog/resolve")
    @router.post("/models/catalog/resolve")
    async def resolve_catalog(
        request: Request,
        principal: ModelCatalogPrincipal = Depends(principal_dependency),
    ) -> dict[str, Any]:
        if not isinstance(principal, ModelCatalogPrincipal):
            raise RuntimeError("principal dependency must return ModelCatalogPrincipal")
        override: Mapping[str, Any] | None = None
        if request.method == "POST":
            try:
                body = await request.json()
            except (ValueError, UnicodeDecodeError):
                raise HTTPException(
                    status_code=400, detail="invalid resolve request"
                ) from None
            values, override = _decode_resolve_body(body)
            query = values.get
        else:
            query = request.query_params.get

        provider_id = query("provider", "").strip()
        model_name = query("model", "").strip()
        base_url = query("base_url", "").strip()
        model_type = _resolve_model_type(query("model_type", ""))
        extra: dict[str, str] = {}
        for key in ("api", "thinking_control", "remote_model_name"):
            value = query(key, "").strip()
            if value:
                extra[key] = value
        provider = (
            get_provider(provider_id)
            if provider_id
            else get_provider(detect_provider(base_url))
        )
        if provider is not None:
            for field in provider.extra_fields:
                if field.secret or field.type == "password":
                    continue
                value = query(field.key, "").strip()
                if value:
                    extra[field.key] = value
        try:
            data = _resolved_payload(
                catalog,
                provider_id=provider_id,
                model_name=model_name,
                base_url=base_url,
                model_type=model_type,
                extra=extra,
                override=override,
                include_endpoint=principal.can_view_integration_secrets,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"success": True, "data": data}

    return router


__all__ = ["ModelCatalogPrincipal", "create_model_catalog_router"]
