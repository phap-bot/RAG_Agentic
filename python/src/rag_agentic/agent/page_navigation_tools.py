"""Tools that offer or open a checked destination in the user's application.

Ported from Tencent/WeKnora's ``internal/agent/tools/open_page.go``; see the
repository LICENSE. Target reads are injected so the host can execute them as
the active user through its normal authorization and visibility checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Mapping, Protocol
from urllib.parse import urlsplit

from rag_agentic.agent.page_action_gate import PageActionGate, PageActionRequest
from rag_agentic.agent.page_tools import quote_page_snapshot
from rag_agentic.agent.round_runner import ToolCallContext
from rag_agentic.models.agent import ToolResult
from rag_agentic.models.api import FunctionDef, Tool
from rag_agentic.models.page_action import PAGE_ACTION_NAVIGATE, PageActionPromptRequest, PageNavigateTarget


TOOL_OPEN_PAGE = "open_page"
TOOL_VIEW_PAGE = "view_page"
MAX_OPEN_PAGE_NOTE_RUNES = 200
MAX_OPEN_PAGE_NAME_RUNES = 255
MAX_OPEN_PAGE_USAGE_RUNES = 2000
MAX_OPEN_PAGE_URL_BYTES = 2048

AGENT_EDITOR_SECTIONS = (
    "basic", "prompts", "model", "multimodal", "conversation", "suggestions", "tools", "mcp",
    "skills", "knowledge", "websearch", "retrieval", "share",
)
SETTINGS_SECTIONS = {
    "general": ("常规设置", "General Settings"),
    "userprofile": ("用户信息", "User Profile"),
    "assistant": ("助手", "Assistant"),
    "mymemory": ("我的记忆", "My memory"),
    "envvars": ("沙箱密钥", "Sandbox secrets"),
    "tenant": ("空间信息", "Workspace Info"),
    "members": ("成员管理", "Members"),
    "chathistory": ("消息管理", "Message Management"),
    "memory": ("长期记忆", "Long-term memory"),
    "models": ("模型管理", "Model Management"),
    "ollama": ("Ollama", "Ollama"),
    "weknoracloud": ("WeKnora Cloud", "WeKnora Cloud"),
    "websearch": ("网络搜索", "Web Search"),
    "vectorstore": ("向量数据库引擎", "Vector DB Engine"),
    "parser": ("解析引擎", "Parser Engine"),
    "storage": ("存储引擎", "Storage Engine"),
    "sandbox": ("沙箱配置", "Sandbox Config"),
    "system": ("版本信息", "Version Info"),
    "system-global": ("系统设置", "System Settings"),
    "model-catalog": ("模型目录", "Model catalog"),
    "runtime-queues": ("任务队列", "Task Queues"),
    "platform-api-keys": ("平台 API Key", "Platform API Keys"),
    "system-audit-log": ("审计日志", "Audit log"),
    "integration-im": ("IM 集成", "IM Integration"),
    "integration-embed": ("网页嵌入", "Web Embed"),
    "integration-api": ("API 集成", "API Integration"),
    "integration-mcpserver": ("MCP Server", "MCP Server"),
    "integration-cli": ("CLI", "CLI"),
    "integration-chrome": ("Chrome 插件", "Chrome Extension"),
    "integration-claw": ("Claw Skill", "Claw Skill"),
}
SYSTEM_SETTINGS_PANELS = {
    "access": ("注册与访问", "Registration and access"),
    "users": ("用户管理", "User management"),
    "tenant": ("空间默认值", "Workspace defaults"),
    "runtime": ("运行与并发", "Runtime and concurrency"),
    "security": ("网络安全", "Network security"),
}
TOOLBOX_SECTIONS = {
    "skills": ("技能管理", "Skill Management"),
    "mcp": ("MCP 服务", "MCP services"),
    "browserconnection": ("浏览器连接", "Browser connection"),
}
OPEN_PAGES = (
    "knowledge_base", "wiki", "agent_editor", "settings_models", "mcp_services", "settings",
    "toolbox", "agents", "knowledge_bases", "organizations", "automations",
)


class PageTargetReader(Protocol):
    """Read a target as the current user and return its model-safe fields."""

    def __call__(self, operation: str, params: Mapping[str, str]) -> Mapping[str, Any] | TargetRead: ...


@dataclass
class OpenPageToolContext:
    tenant_id: int
    user_id: str
    session_id: str
    read_target: PageTargetReader | None = None
    assistant_message_id: str = ""
    request_id: str = ""
    language: str = "en-US"
    attended: bool = False
    emit: Callable[[dict[str, Any]], None] | None = None
    enforce_admin_role: bool = False
    is_admin: bool = False


@dataclass
class TargetRead:
    status: int = 200
    data: Mapping[str, Any] = field(default_factory=dict)
    error_message: str = ""


@dataclass
class OpenPageToolSet:
    gate: PageActionGate | None
    context: OpenPageToolContext
    handlers: Mapping[str, Any]
    definitions: list[Tool]


@dataclass
class _OpenPageInput:
    page: str = ""
    knowledge_base_id: str = ""
    knowledge_id: str = ""
    wiki_slug: str = ""
    agent_id: str = ""
    automation_id: str = ""
    section: str = ""
    panel: str = ""
    model_id: str = ""
    model_draft: dict[str, str] | None = None
    mcp_service_id: str = ""
    mcp_service_draft: dict[str, str] | None = None
    note: str = ""


@dataclass
class _OpenPageLink:
    page: str
    label: str = ""
    detail: str = ""
    note: str = ""
    knowledge_base_id: str = ""
    knowledge_id: str = ""
    wiki_slug: str = ""
    agent_id: str = ""
    automation_id: str = ""
    section: str = ""
    panel: str = ""
    model_id: str = ""
    model_draft: dict[str, str] | None = None
    mcp_service_id: str = ""
    mcp_service_draft: dict[str, str] | None = None
    knowledge_base_name: str = ""
    navigated: bool = False
    return_path: str = ""

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"display_type": TOOL_OPEN_PAGE, "page": self.page, "label": self.label}
        for key in (
            "detail", "note", "knowledge_base_id", "knowledge_id", "wiki_slug", "agent_id",
            "automation_id", "section", "panel", "model_id", "mcp_service_id",
            "knowledge_base_name", "return_path",
        ):
            value = getattr(self, key)
            if value:
                wire[key] = value
        for key in ("model_draft", "mcp_service_draft"):
            value = getattr(self, key)
            if value is not None:
                wire[key] = {name: item for name, item in value.items() if item}
        if self.navigated:
            wire["navigated"] = True
        return wire


_OPEN_DESCRIPTION = (
    "Show the user a button that opens a page in this application: a knowledge base or one of its documents, "
    "a Wiki page, an agent editor tab, model settings, MCP services, a settings section, a toolbox tab, or "
    "the agent, knowledge base, shared space, or automation lists. The settings system-global section can "
    "also take a panel to open a tab such as user management directly. Once the user opens a page, read_page "
    "can read it. To inspect a page yourself, use view_page. This tool can open an existing model or MCP "
    "service for editing, or prefill a new form with model_draft or mcp_service_draft. Use it when the next "
    "step is for the user to inspect or finish something, or when they ask where it is, instead of describing "
    "the way there. Never ask for an API key, token, or password in chat; drafts do not accept credentials. "
    "Offer one button per target after the related work is done, and write the complete answer in the same "
    "reply. The turn ends there. Do not offer a button for the page the user already has open. The user "
    "reviews and saves any form; this tool never saves, and the page opens only when the user clicks. Name "
    "what they still need to fill in."
)
_VIEW_DESCRIPTION = (
    "Open a checked page in the user's browser now and return what it shows, so you can answer about a page "
    "they do not have open: a setting's current value, a settings section, or a list. It takes the same "
    "targets as open_page, without drafts. The user can go back from the card. If their page has unsaved "
    "changes, it is not left and they receive a button instead; ask them to open the page and then read it "
    "with read_page. Use open_page when handing a page to the user."
)
_OPEN_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "page": {
            "type": "string", "enum": list(OPEN_PAGES),
            "description": "Which page to open. Use settings_models or mcp_services to open a specific model or MCP service.",
        },
        "knowledge_base_id": {"type": "string", "description": "Required for knowledge_base and wiki."},
        "knowledge_id": {"type": "string", "description": "knowledge_base only: open this document."},
        "wiki_slug": {"type": "string", "description": "wiki only: open this page; omit for Wiki home."},
        "agent_id": {"type": "string", "description": "agent_editor: the agent to edit."},
        "automation_id": {"type": "string", "description": "automations only: open this automation's runs."},
        "section": {
            "type": "string",
            "description": (
                "The page section. agent_editor: basic, prompts, model, multimodal, conversation, suggestions, "
                "tools, mcp, skills, knowledge, websearch, retrieval, share. settings: general, userprofile, "
                "assistant, mymemory, envvars, tenant, members, chathistory, memory, models, ollama, "
                "weknoracloud, websearch, vectorstore, parser, storage, sandbox, system, system-global, "
                "model-catalog, runtime-queues, platform-api-keys, system-audit-log, integration-im, "
                "integration-embed, integration-api, integration-mcpserver, integration-cli, "
                "integration-chrome, integration-claw. A section the user cannot see opens their first one. "
                "toolbox: skills, mcp, browserconnection."
            ),
        },
        "panel": {
            "type": "string", "enum": list(SYSTEM_SETTINGS_PANELS),
            "description": "settings with section system-global only: access, users, tenant, runtime, or security.",
        },
        "model_id": {"type": "string", "description": "settings_models only: open this model for editing."},
        "model_draft": {
            "type": "object", "description": "settings_models only: new non-secret model fields; user adds its key.", "properties": {
                "type": {"type": "string", "enum": ["chat", "embedding", "rerank", "vllm", "asr"]},
                "source": {"type": "string", "enum": ["remote", "local"]},
                "provider": {"type": "string", "description": "Provider ID."},
                "model_name": {"type": "string", "description": "Provider's model name."},
                "display_name": {"type": "string"},
                "base_url": {"type": "string", "description": "http(s) endpoint when required."},
            }, "required": ["type"], "additionalProperties": False,
        },
        "mcp_service_id": {"type": "string", "description": "mcp_services only: open this service for editing."},
        "mcp_service_draft": {
            "type": "object", "description": "mcp_services only: new service details; user adds credentials.", "properties": {
                "name": {"type": "string"},
                "usage_instructions": {"type": "string", "description": "When agents should use this service."},
                "transport_type": {"type": "string", "enum": ["sse", "http-streamable"]},
                "url": {"type": "string", "description": "http(s) service endpoint."},
                "auth_type": {"type": "string", "enum": ["", "api_key", "oauth"]},
                "api_key_header": {"type": "string"},
            }, "required": ["name", "transport_type", "url"], "additionalProperties": False,
        },
        "note": {"type": "string", "description": "One short line on the button: what the user should check or fill."},
    }, "required": ["page"], "additionalProperties": False,
}


def page_navigation_tool_definitions() -> list[Tool]:
    """Return open_page and view_page definitions, with view-only fields removed."""
    view_parameters = json.loads(json.dumps(_OPEN_PARAMETERS))
    for field_name in ("model_draft", "mcp_service_draft", "note"):
        del view_parameters["properties"][field_name]
    return [
        Tool(type="function", function=FunctionDef(TOOL_OPEN_PAGE, _OPEN_DESCRIPTION, _OPEN_PARAMETERS)),
        Tool(type="function", function=FunctionDef(TOOL_VIEW_PAGE, _VIEW_DESCRIPTION, view_parameters)),
    ]


class _PageNavigationHandler:
    def __init__(self, tool_set: OpenPageToolSet, *, view: bool) -> None:
        self.tool_set = tool_set
        self.view = view

    def execute_with_context(self, arguments: Mapping[str, Any], call_context: ToolCallContext) -> ToolResult:
        try:
            parsed = _parse_input(arguments)
            _validate_input(parsed)
            if self.view and (parsed.model_draft is not None or parsed.mcp_service_draft is not None or parsed.note):
                raise ValueError("view_page takes no draft or note: a form to fill in opens from open_page, for the user to review")
        except (UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return ToolResult(success=False, error=f"invalid arguments: {exc}")

        context = self.tool_set.context
        if _requires_admin(parsed) and context.enforce_admin_role and not context.is_admin:
            return ToolResult(
                success=False,
                error="only workspace admins can add or edit models and MCP services; tell the user to ask an admin",
            )
        try:
            link = _resolve(parsed, context)
        except _TargetError as exc:
            return ToolResult(success=False, error=str(exc))

        button = (
            f"The user now sees a button to open {link.label} under your answer. Nothing was opened or "
            "saved yet: they open it, review the form and save it themselves. Your next reply is the answer "
            "they read: make it complete."
        )
        if not self.view:
            return ToolResult(success=True, output=button, data=link.to_wire())
        return self._navigate(link, button, call_context)

    def _navigate(self, link: _OpenPageLink, button: str, call_context: ToolCallContext) -> ToolResult:
        context = self.tool_set.context
        if self.tool_set.gate is None or not context.attended or context.emit is None:
            return _navigation_fallback(link, "the user's page cannot be reached from this conversation; ask the user instead", button)
        action = PageActionPromptRequest(
            action=PAGE_ACTION_NAVIGATE,
            target=PageNavigateTarget(
                page=link.page,
                knowledge_base_id=link.knowledge_base_id,
                knowledge_id=link.knowledge_id,
                wiki_slug=link.wiki_slug,
                agent_id=link.agent_id,
                automation_id=link.automation_id,
                section=link.section,
                panel=link.panel,
                model_id=link.model_id,
                mcp_service_id=link.mcp_service_id,
            ),
        )
        try:
            result = self.tool_set.gate.request_page_action(PageActionRequest(
                tenant_id=context.tenant_id,
                user_id=context.user_id,
                session_id=call_context.session_id or context.session_id,
                assistant_message_id=call_context.message_id or context.assistant_message_id,
                request_id=context.request_id,
                tool_call_id=call_context.tool_call_id,
                action=action,
                emit=context.emit,
                cancellation_event=call_context.cancellation_event,
            ))
        except Exception as exc:
            return _navigation_fallback(link, f"the page could not be reached: {exc}", button)
        if not result.answered:
            reason = result.reason or "no response"
            return _navigation_fallback(
                link,
                f"the page did not answer ({reason}); the user may have closed the assistant or left the page. Ask the user instead of retrying.",
                button,
            )
        if result.response.declined:
            return _navigation_fallback(
                link,
                "the user turned off page access for the assistant. Ask them to open the page manually.",
                button,
            )
        if result.response.stayed:
            return ToolResult(
                success=True,
                output=(
                    "The user's page has unsaved changes, so it was not left. " + button
                    + " Ask them to open it and tell you when it is open; then read it with read_page."
                ),
                data=link.to_wire(),
            )
        if result.response.error:
            return _navigation_fallback(link, f"the page could not be opened for the user ({result.response.error}). {button}", button)
        link.navigated = True
        link.return_path = result.response.return_path
        output = (
            f"Opened {link.label} for the user; they can go back from the card. Nothing was saved. It shows:\n"
            + quote_page_snapshot(result.response.location, result.response.snapshot)
        )
        return ToolResult(success=True, output=output, data=link.to_wire())


def bind_page_navigation_tools(
    gate: PageActionGate | None,
    context: OpenPageToolContext,
) -> OpenPageToolSet:
    """Bind checked page links and browser navigation to one active turn."""
    tool_set = OpenPageToolSet(gate=gate, context=context, handlers={}, definitions=page_navigation_tool_definitions())
    tool_set.handlers = {
        TOOL_OPEN_PAGE: _PageNavigationHandler(tool_set, view=False),
    }
    tool_set.definitions = [tool for tool in tool_set.definitions if tool.function.name != TOOL_VIEW_PAGE]
    if gate is not None:
        tool_set.handlers[TOOL_VIEW_PAGE] = _PageNavigationHandler(tool_set, view=True)
        tool_set.definitions = page_navigation_tool_definitions()
    return tool_set


def _parse_input(value: Mapping[str, Any]) -> _OpenPageInput:
    allowed = {
        "page", "knowledge_base_id", "knowledge_id", "wiki_slug", "agent_id", "automation_id", "section", "panel",
        "model_id", "model_draft", "mcp_service_id", "mcp_service_draft", "note",
    }
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"unknown field {sorted(unknown)[0]!r}. Drafts take no API keys, tokens or passwords: the user enters those on the page"
        )
    strings = allowed - {"model_draft", "mcp_service_draft"}
    fields: dict[str, Any] = {}
    for name in strings:
        item = value.get(name, "")
        if not isinstance(item, str):
            raise ValueError(f"{name} must be a string")
        fields[name] = item.strip()
    fields["model_draft"] = _parse_draft(value.get("model_draft"), {"type", "source", "provider", "model_name", "display_name", "base_url"}, "model_draft")
    fields["mcp_service_draft"] = _parse_draft(
        value.get("mcp_service_draft"),
        {"name", "usage_instructions", "transport_type", "url", "auth_type", "api_key_header"},
        "mcp_service_draft",
    )
    result = _OpenPageInput(**fields)
    result.note = _truncate(result.note, MAX_OPEN_PAGE_NOTE_RUNES)
    return result


def _parse_draft(value: Any, allowed: set[str], name: str) -> dict[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(
            f"unknown field {sorted(unknown)[0]!r}. Drafts take no API keys, tokens or passwords: the user enters those on the page"
        )
    parsed = {}
    for key, raw in value.items():
        if not isinstance(raw, str):
            raise ValueError(f"{name}.{key} must be a string")
        parsed[key] = raw.strip()
    return parsed


def _validate_input(value: _OpenPageInput) -> None:
    def only(*allowed: str) -> None:
        fields = (
            "knowledge_base_id", "knowledge_id", "wiki_slug", "agent_id", "section", "panel", "model_id",
            "model_draft", "mcp_service_id", "mcp_service_draft", "automation_id",
        )
        for name in fields:
            if getattr(value, name) not in ("", None) and name not in allowed:
                raise ValueError(f"{name} does not apply to page {value.page}")

    if value.page in ("knowledge_base", "wiki"):
        if not value.knowledge_base_id:
            raise ValueError(f"knowledge_base_id is required for page {value.page}")
        only("knowledge_base_id", "wiki_slug" if value.page == "wiki" else "knowledge_id")
    elif value.page == "agent_editor":
        if not value.agent_id:
            raise ValueError("agent_id is required for page agent_editor")
        if value.section and value.section not in AGENT_EDITOR_SECTIONS:
            raise ValueError(f"section must be one of {', '.join(AGENT_EDITOR_SECTIONS)}")
        only("agent_id", "section")
    elif value.page == "settings_models":
        if value.model_id and value.model_draft is not None:
            raise ValueError("give model_id to edit a model or model_draft to add one, not both")
        only("model_id", "model_draft")
        _validate_model_draft(value.model_draft)
    elif value.page == "mcp_services":
        if value.mcp_service_id and value.mcp_service_draft is not None:
            raise ValueError("give mcp_service_id to edit a service or mcp_service_draft to add one, not both")
        only("mcp_service_id", "mcp_service_draft")
        _validate_mcp_draft(value.mcp_service_draft)
    elif value.page in ("settings", "toolbox"):
        sections = SETTINGS_SECTIONS if value.page == "settings" else TOOLBOX_SECTIONS
        if value.section and value.section not in sections:
            raise ValueError(f"section for page {value.page} must be one of {', '.join(sorted(sections))}")
        if value.page == "settings":
            if value.panel:
                if value.section != "system-global":
                    raise ValueError("panel applies only to settings section system-global")
                if value.panel not in SYSTEM_SETTINGS_PANELS:
                    raise ValueError(f"panel must be one of {', '.join(sorted(SYSTEM_SETTINGS_PANELS))}")
            only("section", "panel")
        else:
            only("section")
    elif value.page in ("agents", "knowledge_bases", "organizations"):
        only()
    elif value.page == "automations":
        only("automation_id")
    else:
        raise ValueError(f"page must be one of {', '.join(OPEN_PAGES)}")


def _validate_model_draft(draft: dict[str, str] | None) -> None:
    if draft is None:
        return
    if draft.get("type", "") not in ("chat", "embedding", "rerank", "vllm", "asr"):
        raise ValueError("model_draft.type must be one of chat, embedding, rerank, vllm, asr")
    if draft.get("source", "") not in ("", "remote", "local"):
        raise ValueError("model_draft.source must be remote or local")
    for name in ("provider", "model_name", "display_name"):
        if len(draft.get(name, "")) > MAX_OPEN_PAGE_NAME_RUNES:
            raise ValueError(f"model_draft.{name} must be at most {MAX_OPEN_PAGE_NAME_RUNES} characters")
    if draft.get("base_url"):
        _validate_draft_url("model_draft.base_url", draft["base_url"])


def _validate_mcp_draft(draft: dict[str, str] | None) -> None:
    if draft is None:
        return
    name = draft.get("name", "")
    if not name or len(name) > MAX_OPEN_PAGE_NAME_RUNES:
        raise ValueError(f"mcp_service_draft.name is required, at most {MAX_OPEN_PAGE_NAME_RUNES} characters")
    if len(draft.get("usage_instructions", "")) > MAX_OPEN_PAGE_USAGE_RUNES:
        raise ValueError(f"mcp_service_draft.usage_instructions must be at most {MAX_OPEN_PAGE_USAGE_RUNES} characters")
    if draft.get("transport_type", "") not in ("sse", "http-streamable"):
        raise ValueError("mcp_service_draft.transport_type must be sse or http-streamable; local (stdio) services are set up by the user")
    if draft.get("auth_type", "") not in ("", "api_key", "oauth"):
        raise ValueError("mcp_service_draft.auth_type must be empty, api_key or oauth")
    header = draft.get("api_key_header", "")
    if header and (draft.get("auth_type") != "api_key" or len(header) > 128):
        raise ValueError("mcp_service_draft.api_key_header applies to auth_type api_key only, at most 128 characters")
    _validate_draft_url("mcp_service_draft.url", draft.get("url", ""))


def _validate_draft_url(field_name: str, raw: str) -> None:
    if len(raw.encode("utf-8")) > MAX_OPEN_PAGE_URL_BYTES:
        raise ValueError(f"{field_name} is too long")
    parsed = None
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname
    except ValueError:
        host = None
    if parsed is None or parsed.scheme not in ("http", "https") or not parsed.netloc or not host:
        raise ValueError(f"{field_name} must be an http(s) URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{field_name} must not carry a user name or password")


def _requires_admin(value: _OpenPageInput) -> bool:
    return (
        value.page == "settings_models" and bool(value.model_id or value.model_draft)
    ) or (
        value.page == "mcp_services" and bool(value.mcp_service_id or value.mcp_service_draft)
    )


class _TargetError(RuntimeError):
    pass


def _read(context: OpenPageToolContext, operation: str, params: Mapping[str, str]) -> Mapping[str, Any]:
    if context.read_target is None:
        raise _TargetError(f"{operation} is unavailable")
    try:
        response = context.read_target(operation, params)
    except Exception as exc:
        raise _TargetError(f"{operation} could not be run: {exc}") from exc
    if isinstance(response, TargetRead):
        if response.status < 200 or response.status >= 300:
            message = f": {response.error_message}" if response.error_message else ""
            raise _TargetError(
                f"the target was not found or is not visible to the user ({operation}, HTTP {response.status}){message}"
            )
        response = response.data
    if not isinstance(response, Mapping):
        raise _TargetError(f"{operation} returned an unexpected response")
    return response


def _label(projected: Mapping[str, Any], key: str) -> str:
    value = projected.get(key, "")
    return value.strip() if isinstance(value, str) else ""


def _first_nonempty(*values: str) -> str:
    return next((value.strip() for value in values if value.strip()), "")


def _pick(context: OpenPageToolContext, zh: str, en: str) -> str:
    return zh if context.language.startswith("zh") else en


def _resolve(value: _OpenPageInput, context: OpenPageToolContext) -> _OpenPageLink:
    link = _OpenPageLink(page=value.page, note=value.note)
    if value.page in ("knowledge_base", "wiki"):
        kb = _read(context, "knowledge_base.get", {"knowledge_base_id": value.knowledge_base_id})
        link.knowledge_base_id = value.knowledge_base_id
        link.knowledge_base_name = _label(kb, "name")
        link.label = _first_nonempty(link.knowledge_base_name, value.knowledge_base_id)
        if value.knowledge_id:
            doc = _read(context, "knowledge.get", {"knowledge_id": value.knowledge_id})
            if _label(doc, "knowledge_base_id") != value.knowledge_base_id:
                raise _TargetError("knowledge_id is not a document of that knowledge base")
            link.knowledge_id = value.knowledge_id
            link.detail = _first_nonempty(_label(doc, "title"), _label(doc, "file_name"), value.knowledge_id)
        if value.page == "wiki":
            link.detail = _pick(context, "Wiki 首页", "Wiki home")
            if value.wiki_slug:
                page = _read(context, "wiki.get_page", {"knowledge_base_id": value.knowledge_base_id, "slug": value.wiki_slug})
                link.wiki_slug = value.wiki_slug
                link.detail = _first_nonempty(_label(page, "title"), value.wiki_slug)
    elif value.page == "agent_editor":
        agent = _read(context, "agent.get", {"agent_id": value.agent_id})
        link.agent_id, link.section = value.agent_id, value.section
        link.label = _first_nonempty(_label(agent, "name"), value.agent_id)
    elif value.page == "settings_models":
        link.label = _pick(context, "模型管理", "Models")
        if value.model_id:
            model = _read(context, "model.get", {"model_id": value.model_id})
            link.model_id = value.model_id
            link.detail = _first_nonempty(_label(model, "display_name"), _label(model, "name"), value.model_id)
        elif value.model_draft is not None:
            link.model_draft = value.model_draft
            link.detail = _pick(context, "新模型：", "New model: ") + _first_nonempty(
                value.model_draft.get("display_name", ""), value.model_draft.get("model_name", ""), value.model_draft.get("type", ""),
            )
    elif value.page == "mcp_services":
        link.label = _pick(context, "MCP 服务", "MCP services")
        if value.mcp_service_id:
            service = _read(context, "mcp_service.get", {"mcp_service_id": value.mcp_service_id})
            link.mcp_service_id = value.mcp_service_id
            link.detail = _first_nonempty(_label(service, "name"), value.mcp_service_id)
        elif value.mcp_service_draft is not None:
            link.mcp_service_draft = value.mcp_service_draft
            link.detail = _pick(context, "新服务：", "New service: ") + value.mcp_service_draft["name"]
    elif value.page == "settings":
        link.label = _pick(context, "设置", "Settings")
        if value.section in SETTINGS_SECTIONS:
            link.section = value.section
            link.detail = _pick(context, *SETTINGS_SECTIONS[value.section])
        if value.panel in SYSTEM_SETTINGS_PANELS:
            link.panel = value.panel
            panel_name = _pick(context, *SYSTEM_SETTINGS_PANELS[value.panel])
            link.detail = " / ".join(part for part in (link.detail, panel_name) if part)
    elif value.page == "toolbox":
        link.label = _pick(context, "工具箱", "Toolbox")
        if value.section in TOOLBOX_SECTIONS:
            link.section = value.section
            link.detail = _pick(context, *TOOLBOX_SECTIONS[value.section])
    elif value.page == "agents":
        link.label = _pick(context, "智能体", "Agents")
    elif value.page == "knowledge_bases":
        link.label = _pick(context, "知识库", "Knowledge bases")
    elif value.page == "organizations":
        link.label = _pick(context, "共享空间", "Shared spaces")
    elif value.page == "automations":
        link.label = _pick(context, "自动化", "Automations")
        if value.automation_id:
            automation = _read(context, "automation.get", {"automation_id": value.automation_id})
            link.automation_id = value.automation_id
            link.detail = _first_nonempty(_label(automation, "name"), value.automation_id)
    return link


def _navigation_fallback(link: _OpenPageLink, reason: str, button: str) -> ToolResult:
    return ToolResult(success=True, output=f"The page could not be opened for the user ({reason}). {button}", data=link.to_wire())


def _truncate(value: str, limit: int) -> str:
    return value if len(value) <= limit else value[:limit]
