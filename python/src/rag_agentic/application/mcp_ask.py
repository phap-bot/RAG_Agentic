"""Application orchestration for endpoint-scoped MCP question answering.

The HTTP/MCP host supplies authenticated endpoint access and concrete service
ports. This module owns the policy order shared by transports: choose only the
endpoint's configured agent, resolve retrieval scope, bind sessions to the
endpoint, then execute one QA turn with public web search disabled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class AskEndpoint:
    tenant_id: int
    endpoint_id: str
    name: str
    default_agent_id: str = ""
    knowledge_base_ids: tuple[str, ...] = ()
    restrict_knowledge_bases: bool = False


@dataclass(frozen=True, slots=True)
class AskSession:
    id: str
    tenant_id: int
    owner_id: str


@dataclass(frozen=True, slots=True)
class AskReference:
    knowledge_id: str
    knowledge_title: str
    chunk_id: str
    score: float
    excerpt: str
    images: tuple[Mapping[str, str], ...] = ()

    def as_dict(self) -> dict[str, object]:
        value: dict[str, object] = {
            "knowledge_id": self.knowledge_id,
            "chunk_id": self.chunk_id,
            "excerpt": self.excerpt,
        }
        if self.knowledge_title:
            value["knowledge_title"] = self.knowledge_title
        if self.score:
            value["score"] = self.score
        if self.images:
            value["images"] = [dict(image) for image in self.images]
        return value


@dataclass(frozen=True, slots=True)
class AskExecution:
    answer: str
    references: tuple[AskReference, ...] = ()


class AskAgentAccess(Protocol):
    def get_endpoint_agent(self, tenant_id: int, agent_id: str) -> Mapping[str, Any] | None: ...
    def is_endpoint_agent_allowed(self, agent: Mapping[str, Any], tenant_id: int) -> bool: ...


class AskKnowledgeAccess(Protocol):
    def select_knowledge_bases(
        self, endpoint: AskEndpoint, selectors: Sequence[str]
    ) -> Sequence[str]: ...
    def allowed_knowledge_bases(self, endpoint: AskEndpoint) -> Sequence[str]: ...


class AskSessionAccess(Protocol):
    def endpoint_owner_id(self, tenant_id: int, endpoint_id: str) -> str: ...
    def get_session(self, tenant_id: int, session_id: str) -> AskSession | None: ...
    def create_session(
        self, tenant_id: int, title: str, description: str, owner_id: str
    ) -> AskSession: ...


class AskRunner(Protocol):
    def run(
        self,
        *,
        session: AskSession,
        agent: Mapping[str, Any],
        question: str,
        knowledge_base_ids: Sequence[str] | None,
        web_search_enabled: bool,
    ) -> AskExecution: ...


@dataclass(frozen=True, slots=True)
class AskResponse:
    answer: str
    session_id: str
    agent_id: str
    references: tuple[AskReference, ...]

    def structured_content(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "references": [reference.as_dict() for reference in self.references],
        }

    def text_content(self) -> str:
        lines = [self.answer]
        if self.references:
            lines.extend(("", "Sources:"))
            for index, reference in enumerate(self.references, 1):
                title = reference.knowledge_title or reference.knowledge_id
                lines.append(f"[{index}] {title} (document {reference.knowledge_id})")
                lines.extend(f"  Image: {image['url']!r}" for image in reference.images if image.get("url"))
        lines.extend(("", f"session_id: {self.session_id}"))
        return "\n".join(lines)


class MCPAskService:
    """Execute one endpoint-authorized ask request through application ports."""

    def __init__(
        self,
        agents: AskAgentAccess,
        knowledge: AskKnowledgeAccess,
        sessions: AskSessionAccess,
        runner: AskRunner,
        *,
        builtin_agent_id: str = "builtin-quick-answer",
    ) -> None:
        self._agents = agents
        self._knowledge = knowledge
        self._sessions = sessions
        self._runner = runner
        self._builtin_agent_id = builtin_agent_id

    def ask(
        self,
        endpoint: AskEndpoint,
        question: str,
        *,
        session_id: str = "",
        knowledge_base_ids: Sequence[str] = (),
    ) -> AskResponse:
        question = question.strip()
        if not question:
            raise ValueError("question is required")

        agent_id = endpoint.default_agent_id.strip() or self._builtin_agent_id
        agent = self._agents.get_endpoint_agent(endpoint.tenant_id, agent_id)
        if agent is None or not self._agents.is_endpoint_agent_allowed(agent, endpoint.tenant_id):
            raise ValueError(f"the agent configured on this endpoint ({agent_id!r}) is not available")

        selected_ids = self._resolve_knowledge_bases(endpoint, agent, knowledge_base_ids)
        session = self._resolve_session(endpoint, session_id, question)
        execution = self._runner.run(
            session=session,
            agent=agent,
            question=question,
            knowledge_base_ids=selected_ids,
            # MCP ask must not enable public web access implicitly through the
            # builtin quick-answer agent's defaults.
            web_search_enabled=False,
        )
        answer = execution.answer.strip() or "No answer could be produced for this question."
        return AskResponse(answer, session.id, str(agent.get("id", agent_id)), execution.references)

    def _resolve_knowledge_bases(
        self, endpoint: AskEndpoint, agent: Mapping[str, Any], requested: Sequence[str]
    ) -> tuple[str, ...] | None:
        selectors = tuple(item.strip() for item in requested if item.strip())
        if selectors:
            return tuple(self._knowledge.select_knowledge_bases(endpoint, selectors))
        if endpoint.restrict_knowledge_bases:
            return tuple(self._knowledge.allowed_knowledge_bases(endpoint))

        config = agent.get("config")
        config = config if isinstance(config, Mapping) else {}
        mode = str(config.get("kb_selection_mode", "")).strip().lower()
        configured_ids = config.get("knowledge_bases") or ()
        if mode == "none" or (mode in ("", "selected") and not configured_ids):
            return tuple(self._knowledge.allowed_knowledge_bases(endpoint))
        # None deliberately means the agent's configured retrieval scope.
        return None

    def _resolve_session(self, endpoint: AskEndpoint, session_id: str, question: str) -> AskSession:
        owner_id = self._sessions.endpoint_owner_id(endpoint.tenant_id, endpoint.endpoint_id)
        if session_id.strip():
            session = self._sessions.get_session(endpoint.tenant_id, session_id.strip())
            if session is None or session.owner_id != owner_id:
                raise ValueError(f"session {session_id.strip()!r} was not found on this endpoint")
            return session
        title = _truncate_runes(question, 60)
        return self._sessions.create_session(
            endpoint.tenant_id,
            title,
            f"MCP endpoint {endpoint.name}",
            owner_id,
        )


def _truncate_runes(value: str, limit: int) -> str:
    """Truncate Unicode code points to match Go's rune-based title bound."""
    return "".join(list(value)[:limit])


__all__ = [
    "AskEndpoint",
    "AskExecution",
    "AskReference",
    "AskResponse",
    "AskSession",
    "MCPAskService",
]
