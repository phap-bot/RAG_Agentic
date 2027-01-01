"""Ollama chat request and response mappings.

Ported from ``internal/models/chat/ollama.go`` and Ollama's chat wire
contracts (see the repository LICENSE).
"""

from __future__ import annotations

import base64
import json
import logging
import re
from datetime import datetime
from typing import Any, Iterable

from rag_agentic.models.api import (
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    Options,
    StorageImageReader,
    TokenUsage,
    Tool,
    ToolCall,
    neutralize_message_special_tokens,
    resolve_image_url_for_llm,
)
from rag_agentic.models.http_transport import (
    HTTPClientConfig,
    HTTPError,
    SSRFHTTPClient,
)
from rag_agentic.models.security import validate_url_for_ssrf


MAX_IMAGE_BYTES = 20 << 20
_RFC3339_PATTERN = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?(Z|[+-]\d{2}:\d{2})$"
)
logger = logging.getLogger(__name__)


def _json_value(value: Any) -> Any:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON value: {exc}") from exc
    return value


def resolve_image_for_ollama(
    image_url: str,
    image_resolver: StorageImageReader | None = None,
) -> bytes | None:
    """Resolve stored/data images or fetch a public remote image safely."""
    if image_url.startswith("data:"):
        marker = ";base64,"
        index = image_url.find(marker)
        if index < 0:
            return None
        try:
            encoded = (
                image_url[index + len(marker) :].replace("\r", "").replace("\n", "")
            )
            data = base64.b64decode(encoded, validate=True)
        except (ValueError, TypeError):
            return None
        return data

    resolved = resolve_image_url_for_llm(image_url, image_resolver)
    if resolved.startswith("data:"):
        return resolve_image_for_ollama(resolved)
    if not image_url.startswith(("http://", "https://")):
        return None
    try:
        validate_url_for_ssrf(image_url)
        response = SSRFHTTPClient(
            HTTPClientConfig(timeout=30, max_redirects=5)
        ).request("GET", image_url)
        try:
            data = response.read(MAX_IMAGE_BYTES)
        finally:
            response.close()
        return data
    except (OSError, ValueError, HTTPError):
        logger.warning("[image-resolve] failed to fetch remote image %s", image_url)
        return None


def _parse_go_atoi(value: str) -> int | None:
    """Parse the signed ASCII decimal form accepted by Go's ``strconv.Atoi``."""
    if not value:
        return None
    digits = value[1:] if value[0] in "+-" else value
    if not digits or any(char < "0" or char > "9" for char in digits):
        return None
    parsed = int(value)
    if not -(1 << 63) <= parsed <= (1 << 63) - 1:
        return None
    return parsed


def _tool_call_from(call: ToolCall, position: int) -> dict[str, Any]:
    parsed_id = _parse_go_atoi(call.id)
    if parsed_id is not None:
        call_id = ""
        index = parsed_id
    else:
        call_id = call.id
        index = position
    try:
        arguments = (
            _json_value(call.function.arguments) if call.function.arguments else {}
        )
    except (UnicodeDecodeError, ValueError):
        arguments = {}
    if not isinstance(arguments, dict):
        arguments = {}
    function: dict[str, Any] = {
        "index": index,
        "name": call.function.name,
        "arguments": arguments,
    }
    wire: dict[str, Any] = {"function": function}
    if call_id:
        wire["id"] = call_id
    return wire


def _convert_messages(
    messages: Iterable[Message], image_resolver: StorageImageReader | None
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for original in messages:
        message = neutralize_message_special_tokens(original)
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.tool_calls:
            item["tool_calls"] = [
                _tool_call_from(call, index)
                for index, call in enumerate(message.tool_calls)
            ]
        if message.role == "tool":
            item["tool_name"] = message.name
            if message.tool_call_id and _parse_go_atoi(message.tool_call_id) is None:
                item["tool_call_id"] = message.tool_call_id

        image_urls = list(message.images)
        if message.multi_content:
            content_parts: list[str] = []
            image_urls = list(message.images)
            for part in message.multi_content:
                if part.type == "text":
                    content_parts.append(part.text)
                elif part.type == "image_url" and part.image_url is not None:
                    if part.image_url.url:
                        image_urls.append(part.image_url.url)
            if not message.content:
                item["content"] = "".join(content_parts)
        if image_urls and message.role == "user":
            images = [
                image
                for url in image_urls
                if (image := resolve_image_for_ollama(url, image_resolver)) is not None
            ]
            if images:
                item["images"] = [
                    base64.b64encode(image).decode("ascii") for image in images
                ]
        output.append(item)
    return output


def _tool_to(tool: Tool) -> dict[str, Any]:
    function: dict[str, Any] = {"name": tool.function.name}
    if tool.function.description:
        function["description"] = tool.function.description
    parameters = tool.function.parameters
    try:
        parameters = (
            _json_value(parameters) if parameters not in (None, b"", "") else {}
        )
    except (UnicodeDecodeError, ValueError):
        parameters = {}
    function["parameters"] = _tool_parameters(parameters)
    return {"type": tool.type, "function": function}


def _tool_parameters(raw: Any) -> dict[str, Any]:
    """Map JSON Schema into Ollama v0.23's typed ToolFunctionParameters."""
    schema = raw if isinstance(raw, dict) else {}
    result: dict[str, Any] = {
        "type": schema.get("type") if isinstance(schema.get("type"), str) else "",
        "properties": None,
    }
    for source, target in (("$defs", "$defs"), ("items", "items")):
        value = schema.get(source)
        if value is not None:
            result[target] = value
    required = schema.get("required")
    if (
        isinstance(required, list)
        and all(isinstance(name, str) for name in required)
        and required
    ):
        result["required"] = required
    properties = schema.get("properties")
    if isinstance(properties, dict):
        result["properties"] = {
            name: _tool_property(value)
            for name, value in properties.items()
            if isinstance(value, dict)
        }
    return result


def _tool_property(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields represented by Ollama's ToolProperty struct."""
    result: dict[str, Any] = {}
    type_value = raw.get("type")
    if isinstance(type_value, str):
        result["type"] = type_value
    elif isinstance(type_value, list) and all(
        isinstance(value, str) for value in type_value
    ):
        if len(type_value) == 1:
            result["type"] = type_value[0]
        elif type_value:
            result["type"] = type_value
    for field in ("items", "description", "enum", "required"):
        value = raw.get(field)
        if value is None or value == "" or value == []:
            continue
        if field in ("enum", "required") and not isinstance(value, list):
            continue
        if field == "required" and not all(isinstance(name, str) for name in value):
            continue
        if field == "description" and not isinstance(value, str):
            continue
        result[field] = value
    any_of = raw.get("anyOf")
    if isinstance(any_of, list) and any_of:
        result["anyOf"] = [
            _tool_property(branch) if isinstance(branch, dict) else {}
            for branch in any_of
        ]
    nested = raw.get("properties")
    if isinstance(nested, dict):
        result["properties"] = {
            name: _tool_property(value)
            for name, value in nested.items()
            if isinstance(value, dict)
        }
    return result


def build_chat_request(
    messages: Iterable[Message],
    options: Options | None,
    *,
    model: str,
    stream: bool = False,
    image_resolver: StorageImageReader | None = None,
) -> dict[str, Any]:
    """Build Ollama's ``/api/chat`` JSON request."""
    request: dict[str, Any] = {
        "model": model,
        "messages": _convert_messages(messages, image_resolver),
        "stream": stream,
        "options": {},
    }
    if options is None:
        return request

    if options.runtime_notice:
        request["messages"].append({"role": "user", "content": options.runtime_notice})
    request["options"]["temperature"] = options.temperature
    if options.top_p > 0:
        request["options"]["top_p"] = options.top_p
    budget = options.completion_budget()
    if budget > 0:
        request["options"]["num_predict"] = budget
    level, requested = options.reasoning()
    if requested:
        request["think"] = level != "off"
    if options.format not in (None, b"", ""):
        request["format"] = _json_value(options.format)
    if options.tools:
        request["tools"] = [_tool_to(tool) for tool in options.tools]
    return request


def tool_call_to(raw: Any) -> LLMToolCall:
    """Convert one Ollama function call to the neutral chat contract."""
    if not isinstance(raw, dict):
        raise ValueError("Ollama tool call must be an object")
    function = raw.get("function") or {}
    if not isinstance(function, dict):
        raise ValueError("Ollama tool call function must be an object")
    call_id = raw.get("id") or str(function.get("index", 0))
    arguments = function.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    return LLMToolCall(
        id=str(call_id),
        type="function",
        function=FunctionCall(
            name=str(function.get("name") or ""),
            arguments=json.dumps(arguments, separators=(",", ":"), ensure_ascii=False),
        ),
    )


def parse_chat_response(raw: Any) -> ChatResponse:
    raw = validate_chat_chunk(raw)
    message = raw.get("message") or {}
    if not isinstance(message, dict):
        raise ValueError("Ollama chat response message must be an object")
    content = message.get("content") or ""
    thinking = message.get("thinking") or ""
    if not isinstance(content, str) or not isinstance(thinking, str):
        raise ValueError("Ollama message content and thinking must be strings")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list):
        raise ValueError("Ollama message tool_calls must be an array")
    eval_count = raw.get("eval_count", 0) or 0
    prompt_count = raw.get("prompt_eval_count", 0) or 0
    if type(eval_count) is not int or type(prompt_count) is not int:
        raise ValueError("Ollama token counts must be integers")
    usage = TokenUsage()
    if eval_count > 0:
        usage.prompt_tokens = prompt_count
        usage.completion_tokens = eval_count
        usage.total_tokens = prompt_count + eval_count
    usage.mark_prompt_cache_unsupported()
    finish_reason = raw.get("done_reason") or ""
    if not isinstance(finish_reason, str):
        raise ValueError("Ollama done_reason must be a string")
    return ChatResponse(
        content=content or thinking,
        tool_calls=[tool_call_to(call) for call in calls],
        finish_reason=finish_reason,
        usage=usage,
    )


def validate_chat_chunk(raw: Any) -> dict[str, Any]:
    """Validate typed fields decoded by the official Ollama Go API structs."""
    if not isinstance(raw, dict):
        raise ValueError("Ollama chat response must be an object")
    for field in ("model", "done_reason"):
        if raw.get(field) is not None and not isinstance(raw[field], str):
            raise ValueError(f"Ollama {field} must be a string")
    created_at = raw.get("created_at")
    if created_at is not None:
        if not isinstance(created_at, str):
            raise ValueError("Ollama created_at must be an RFC3339 timestamp")
        match = _RFC3339_PATTERN.fullmatch(created_at)
        if match is None:
            raise ValueError("Ollama created_at must be an RFC3339 timestamp")
        timestamp = match.group(1)
        fraction = match.group(2) or ""
        zone = "+00:00" if match.group(3) == "Z" else match.group(3)
        try:
            # ``datetime`` accepts at most six fractional digits. Go's RFC3339
            # parser accepts nanosecond timestamps, so validate the full digit
            # sequence with the regex and pass only Python's microsecond
            # precision to ``fromisoformat``.
            datetime.fromisoformat(timestamp + fraction[:6] + zone)
        except ValueError as exc:
            raise ValueError("Ollama created_at must be an RFC3339 timestamp") from exc
    if raw.get("done") is not None and type(raw["done"]) is not bool:
        raise ValueError("Ollama done must be a boolean")
    for field in (
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
    ):
        value = raw.get(field)
        if value is not None and (
            type(value) is not int or not -(1 << 63) <= value < (1 << 63)
        ):
            raise ValueError(f"Ollama {field} must be a 64-bit integer")
    message = raw.get("message")
    if message is not None:
        if not isinstance(message, dict):
            raise ValueError("Ollama message must be an object")
        for field in ("role", "content", "thinking", "tool_name", "tool_call_id"):
            if message.get(field) is not None and not isinstance(message[field], str):
                raise ValueError(f"Ollama message {field} must be a string")
        images = message.get("images")
        if images is not None and (
            not isinstance(images, list)
            or any(not isinstance(image, str) for image in images)
        ):
            raise ValueError("Ollama message images must be an array of strings")
        calls = message.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise ValueError("Ollama message tool_calls must be an array")
            for call in calls:
                if not isinstance(call, dict):
                    raise ValueError("Ollama tool call must be an object")
                if call.get("id") is not None and not isinstance(call["id"], str):
                    raise ValueError("Ollama tool call id must be a string")
                function = call.get("function")
                if function is not None:
                    if not isinstance(function, dict):
                        raise ValueError("Ollama tool call function must be an object")
                    if (
                        function.get("index") is not None
                        and (
                            type(function["index"]) is not int
                            or not -(1 << 63) <= function["index"] < (1 << 63)
                        )
                    ):
                        raise ValueError("Ollama tool call index must be a 64-bit integer")
                    if function.get("name") is not None and not isinstance(
                        function["name"], str
                    ):
                        raise ValueError("Ollama tool function name must be a string")
                    arguments = function.get("arguments")
                    if arguments is not None and not isinstance(arguments, dict):
                        raise ValueError("Ollama tool arguments must be an object")
    error = raw.get("error")
    if error is not None and not isinstance(error, str):
        raise ValueError("Ollama error must be a string")
    return raw
