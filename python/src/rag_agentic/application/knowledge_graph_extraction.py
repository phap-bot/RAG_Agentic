"""Run one retryable, chunk-scoped knowledge graph extraction task.

Ports Go ``ChunkExtractService.Handle`` and the structured extraction prompt
formatter. Graph persistence is an adapter so deployments can bind their graph
store without coupling the LLM workflow to Neo4j.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import logging
import re
import sys
from typing import Any, Protocol

from rag_agentic.application.chat_completion import ChatModelService, complete_chat
from rag_agentic.application.json_repair import repair_unescaped_value_quotes
from rag_agentic.application.knowledge_process_config import (
    ExtractProcessConfig,
    GraphNodeProcessConfig,
    GraphRelationProcessConfig,
    process_overrides_from_metadata,
    resolve_process_config,
)
from rag_agentic.models.api import Message, Options
from rag_agentic.transport.sync_task import TaskExecutionContext

logger = logging.getLogger(__name__)

MAX_GRAPH_EXTRACTION_TOKENS = 8192
GRAPH_EXTRACTION_TEMPERATURE = 0.3
_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)\s*\n?([\s\S]*?)```")


class GraphExtractionRepository(Protocol):
    def latest_attempt(self, knowledge_id: str) -> int: ...

    def get_graph_knowledge(
        self, tenant_id: int, knowledge_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_graph_knowledge_base(
        self, tenant_id: int, knowledge_base_id: str
    ) -> Mapping[str, Any] | None: ...

    def get_graph_chunk(
        self, tenant_id: int, knowledge_id: str, knowledge_base_id: str, chunk_id: str
    ) -> Mapping[str, Any] | None: ...

    def release_subtask_slot(
        self, tenant_id: int, knowledge_id: str, attempt: int
    ) -> None: ...


class GraphWriter(Protocol):
    def add_graph(
        self,
        knowledge_base_id: str,
        knowledge_id: str,
        graph: Mapping[str, Any],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class GraphExtractionPromptConfig:
    description: str
    examples: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class GraphExtractionDependencies:
    repository: GraphExtractionRepository
    model_service: ChatModelService
    graph_writer: GraphWriter
    prompt: GraphExtractionPromptConfig


@dataclass(frozen=True, slots=True)
class GraphExtractionResult:
    outcome: str
    nodes_added: int = 0
    relations_added: int = 0
    sample_nodes: tuple[str, ...] = ()
    sample_relations: tuple[str, ...] = ()


def build_graph_extraction_messages(
    config: ExtractProcessConfig,
    prompt: GraphExtractionPromptConfig,
    content: str,
) -> tuple[Message, Message]:
    """Build the same structured Q/A prompt and examples used by Go Extractor."""
    description = prompt.description
    if config.tags:
        tags_json = json.dumps(config.tags, ensure_ascii=False, separators=(",", ":"))
        if "%s" in description:
            description = description.replace("%s", tags_json, 1)
        else:
            description = description.replace("{{tags}}", tags_json)
    elif "{{tags}}" in description:
        description = description.replace("{{tags}}", "[]")
    additional = config.custom_instructions.strip()
    if additional:
        description += (
            "\n\n## Additional instructions from the knowledge base owner\n"
            + additional
            + "\n"
        )
    lines = [description]
    examples = _effective_examples(config, prompt.examples)
    if examples:
        lines.append("# Examples")
        for example in examples:
            lines.append("Q: " + str(example.get("text") or "").strip())
            lines.append("A: " + format_graph_example(example))
            lines.append("")
    system = "\n".join(lines)
    user = "# Question\nQ: " + content + "\nA:"
    return Message(role="system", content=system), Message(role="user", content=user)


def format_graph_example(example: Mapping[str, Any]) -> str:
    """Serialize configured extraction examples into Go's list-of-objects form."""
    rows: list[dict[str, Any]] = []
    nodes = example.get("node")
    if nodes is None:
        nodes = example.get("nodes")
    for node in nodes or ():
        if not isinstance(node, Mapping):
            continue
        row: dict[str, Any] = {"entity": str(node.get("name") or "")}
        attributes = node.get("attributes")
        if attributes:
            row["entity_attributes"] = list(attributes)
        rows.append(row)
    relations = example.get("relation")
    if relations is None:
        relations = example.get("relations")
    for relation in relations or ():
        if isinstance(relation, Mapping):
            rows.append(
                {
                    "entity1": str(relation.get("node1") or ""),
                    "entity2": str(relation.get("node2") or ""),
                    "relation": str(relation.get("type") or ""),
                }
            )
    return "```json\n" + json.dumps(rows, ensure_ascii=False, indent=2) + "\n```"


def parse_graph_extraction_output(content: str) -> dict[str, Any]:
    """Parse graph JSON, merge duplicate nodes, and restore missing endpoints."""
    source = content.strip()
    if not source:
        raise ValueError("empty graph extraction response")
    fences = list(_FENCE.finditer(source))
    valid_fences = [
        match for match in fences if match.group(1).casefold() in {"", "json"}
    ]
    if valid_fences:
        source = valid_fences[0].group(2).strip()
    elif fences:
        source = fences[0].group(2).strip()
    else:
        source = _strip_fences_and_extract(source) or source
    try:
        decoded = json.loads(source)
    except json.JSONDecodeError as exc:
        repaired = repair_unescaped_value_quotes(source)
        repaired_ok = False
        try:
            if repaired != source:
                decoded = json.loads(repaired)
                repaired_ok = True
        except json.JSONDecodeError:
            pass
        if not repaired_ok:
            if not any(char in content for char in "{["):
                raise ModelDeclinedError("model output is prose, not extractable graph JSON") from exc
            raise ValueError(f"invalid graph extraction JSON: {exc}") from exc
    rows = [decoded] if isinstance(decoded, Mapping) else decoded
    if not isinstance(rows, list):
        raise ValueError("graph extraction output must be an object or array")
    if rows and not any(isinstance(row, Mapping) for row in rows):
        raise ValueError("each item in the sequence must be a mapping")

    nodes: list[dict[str, Any]] = []
    node_map: dict[str, dict[str, Any]] = {}
    relations: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("entity") is not None:
            name = _string_value(row.get("entity"))
            attrs = row.get("entity_attributes")
            attributes = [_string_value(item) for item in attrs] if isinstance(attrs, list) else []
            if name not in node_map:
                node = {"name": name, "chunks": [], "attributes": attributes}
                node_map[name] = node
                nodes.append(node)
            else:
                # Match Go Formater.rebuildGraph: each later duplicate's
                # attributes precede the earlier node's attributes, and
                # repeated values are preserved.
                node_map[name]["attributes"] = (
                    attributes + node_map[name]["attributes"]
                )
        elif row.get("entity1") is not None and row.get("entity2") is not None:
            source_name = _string_value(row.get("entity1"))
            target_name = _string_value(row.get("entity2"))
            if source_name == target_name:
                continue
            relations.append(
                {
                    "node1": source_name,
                    "node2": target_name,
                    "type": _string_value(row.get("relation")),
                }
            )
            for name in (source_name, target_name):
                if name not in node_map:
                    node = {"name": name, "chunks": [], "attributes": []}
                    node_map[name] = node
                    nodes.append(node)
    return {"text": "", "node": nodes, "relation": relations}


def _strip_fences_and_extract(content: str) -> str:
    """Recover an open Markdown fence or JSON payload embedded in prose."""
    trimmed = content.strip()
    if not trimmed:
        return ""
    fence_start = trimmed.find("```")
    if fence_start >= 0:
        remainder = trimmed[fence_start + 3 :]
        newline = remainder.find("\n")
        if newline >= 0:
            first_line = remainder[:newline].strip()
            if not first_line or _is_likely_language_tag(first_line):
                remainder = remainder[newline + 1 :]
        fence_end = remainder.find("```")
        if fence_end >= 0:
            remainder = remainder[:fence_end]
        recovered = remainder.strip().strip("`").strip()
        if recovered:
            return recovered
    return _extract_json_like(trimmed)


def _is_likely_language_tag(value: str) -> bool:
    return bool(value) and len(value) <= 16 and all(
        char.isascii() and (char.isalnum() or char in "_+-") for char in value
    )


def _extract_json_like(content: str) -> str:
    """Return the first balanced outer JSON object or array substring."""
    starts = [(content.find(char), char) for char in "{["]
    starts = [(index, char) for index, char in starts if index >= 0]
    if not starts:
        return ""
    start, opener = min(starts)
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = escaped = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return content[start : index + 1].strip()
    return ""


def handle_graph_extraction_task(
    raw_payload: bytes | str,
    task_context: TaskExecutionContext,
    dependencies: GraphExtractionDependencies,
) -> GraphExtractionResult:
    """Execute one Go-compatible chunk extraction delivery."""
    payload = _decode_payload(raw_payload)
    tenant_id = _positive_int(payload, "tenant_id")
    chunk_id = _required_string(payload, "chunk_id")
    # Go's older in-flight deliveries omit both binding fields. Their chunk
    # row remains the source of truth for those IDs.
    knowledge_id = _optional_string(payload, "knowledge_id")
    knowledge_base_id = _optional_string(payload, "knowledge_base_id")
    model_id = _required_string(payload, "model_id")
    attempt = _integer(payload.get("attempt"))
    repository = dependencies.repository

    if knowledge_id and attempt > 0 and repository.latest_attempt(knowledge_id) > attempt:
        return GraphExtractionResult("attempt_superseded")

    terminal = False
    try:
        chunk = repository.get_graph_chunk(
            tenant_id, knowledge_id, knowledge_base_id, chunk_id
        )
        if chunk is None:
            terminal = True
            return GraphExtractionResult("chunk_missing")
        if (
            int(chunk.get("tenant_id") or 0) != tenant_id
            or (knowledge_id and chunk.get("knowledge_id") != knowledge_id)
            or (knowledge_base_id and chunk.get("knowledge_base_id") != knowledge_base_id)
        ):
            raise ValueError("graph task chunk binding changed")
        knowledge_id = str(chunk.get("knowledge_id") or "")
        knowledge_base_id = str(chunk.get("knowledge_base_id") or "")
        if not knowledge_id or not knowledge_base_id:
            raise ValueError("graph chunk is missing its knowledge binding")
        knowledge = repository.get_graph_knowledge(tenant_id, knowledge_id)
        if knowledge is None:
            terminal = True
            return GraphExtractionResult("knowledge_missing")
        if int(knowledge.get("tenant_id") or 0) != tenant_id or (
            knowledge.get("knowledge_base_id") != knowledge_base_id
        ):
            raise ValueError("graph task knowledge binding changed")
        if knowledge.get("parse_status") in {"cancelled", "deleting"}:
            terminal = True
            return GraphExtractionResult("knowledge_aborted")
        kb = repository.get_graph_knowledge_base(tenant_id, knowledge_base_id)
        if kb is None or int(kb.get("tenant_id") or 0) != tenant_id:
            raise LookupError(f"knowledge base {knowledge_base_id} not found")

        try:
            overrides = process_overrides_from_metadata(knowledge.get("metadata"))
        except (TypeError, ValueError):
            overrides = None
        extraction = resolve_process_config(kb, overrides).extract_config
        if not extraction.enabled:
            terminal = True
            return GraphExtractionResult("extract_disabled")

        model = dependencies.model_service.get_chat_model(tenant_id, model_id)
        messages = build_graph_extraction_messages(
            extraction, dependencies.prompt, str(chunk.get("content") or "")
        )
        response = complete_chat(
            model,
            messages,
            Options(
                temperature=GRAPH_EXTRACTION_TEMPERATURE,
                max_tokens=MAX_GRAPH_EXTRACTION_TOKENS,
                thinking=False,
            ),
            purpose="entity_extraction",
        )
        try:
            graph = parse_graph_extraction_output(response.content)
        except ModelDeclinedError:
            if not _model_stopped(response.finish_reason):
                raise ValueError(
                    "graph extraction stopped before JSON "
                    f"(finish_reason={response.finish_reason!r})"
                )
            terminal = True
            logger.info("graph extraction model declined chunk_id=%s", chunk_id)
            return GraphExtractionResult("model_declined")

        # Re-read after the model call, as Go does, so a deleted chunk is never
        # reintroduced into a graph after a concurrent document replacement.
        current_chunk = repository.get_graph_chunk(
            tenant_id, knowledge_id, knowledge_base_id, chunk_id
        )
        if current_chunk is None:
            terminal = True
            return GraphExtractionResult("chunk_disappeared")
        for node in graph["node"]:
            node["chunks"] = [chunk_id]
        dependencies.graph_writer.add_graph(knowledge_base_id, knowledge_id, graph)
        nodes = tuple(str(node.get("name") or "") for node in graph["node"][:2])
        relations = tuple(
            f"{relation['node1']} --[{relation['type']}]--> {relation['node2']}"
            for relation in graph["relation"][:2]
        )
        terminal = True
        return GraphExtractionResult(
            "completed",
            nodes_added=len(graph["node"]),
            relations_added=len(graph["relation"]),
            sample_nodes=nodes,
            sample_relations=relations,
        )
    except Exception:
        if not _will_retry(task_context):
            terminal = True
        raise
    finally:
        if attempt > 0 and knowledge_id and (terminal or sys.exc_info()[0] is None or not _will_retry(task_context)):
            try:
                repository.release_subtask_slot(tenant_id, knowledge_id, attempt)
            except Exception:
                logger.exception(
                    "failed to drain graph subtask slot tenant=%d knowledge=%s attempt=%d",
                    tenant_id,
                    knowledge_id,
                    attempt,
                )


class ModelDeclinedError(ValueError):
    """The model returned prose rather than the requested graph structure."""


def _effective_examples(
    config: ExtractProcessConfig, defaults: Sequence[Mapping[str, Any]]
) -> tuple[Mapping[str, Any], ...]:
    if config.text or config.nodes or config.relations:
        return (
            {
                "text": config.text,
                "node": [_node_mapping(node) for node in config.nodes if node is not None],
                "relation": [
                    _relation_mapping(relation)
                    for relation in config.relations
                    if relation is not None
                ],
            },
        )
    return tuple(defaults)


def _node_mapping(node: GraphNodeProcessConfig) -> dict[str, Any]:
    return {"name": node.name, "attributes": list(node.attributes)}


def _relation_mapping(relation: GraphRelationProcessConfig) -> dict[str, str]:
    return {"node1": relation.node1, "node2": relation.node2, "type": relation.type}


def _model_stopped(reason: str) -> bool:
    normalized = reason.strip().casefold()
    return bool(normalized) and normalized not in {
        "incomplete", "length", "max_tokens", "max_output_tokens"
    }


def _will_retry(context: TaskExecutionContext) -> bool:
    return context.retry.retried < context.retry.max_retry


def _decode_payload(raw: bytes | str) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise ValueError("invalid graph extraction task payload") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("graph extraction task payload must be an object")
    return payload


def _required_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"graph extraction task {key} is required")
    return value.strip()


def _optional_string(payload: Mapping[str, Any], key: str) -> str:
    value = payload.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"graph extraction task {key} must be a string")
    return value.strip()


def _integer(value: Any) -> int:
    return value if type(value) is int else 0


def _positive_int(payload: Mapping[str, Any], key: str) -> int:
    value = _integer(payload.get(key))
    if value <= 0:
        raise ValueError(f"graph extraction task {key} must be positive")
    return value


def _string_value(value: Any) -> str:
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


__all__ = [
    "GraphExtractionDependencies",
    "GraphExtractionPromptConfig",
    "GraphExtractionResult",
    "GraphExtractionRepository",
    "GraphWriter",
    "ModelDeclinedError",
    "build_graph_extraction_messages",
    "handle_graph_extraction_task",
    "parse_graph_extraction_output",
]
