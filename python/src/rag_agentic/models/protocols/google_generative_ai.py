"""Native Google Gemini generateContent request and response mapping.

Ported from Tencent/WeKnora's ``internal/models/api/googlegenai/request.go``
and ``client.go`` (see the repository LICENSE).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
import mimetypes
import secrets
from typing import Any, BinaryIO, Callable, Iterator, Mapping, Sequence
from urllib.parse import unquote_to_bytes, urlsplit

from rag_agentic.models.api import (
    API,
    ChatResponse,
    FunctionCall,
    LLMToolCall,
    Message,
    Options,
    REASONING_AUTO,
    REASONING_OFF,
    StorageImageReader,
    ThinkingLevelMap,
    TokenUsage,
    neutralize_message_special_tokens,
    resolve_image_url_for_llm,
    signature_for,
    tag_signature,
)
from rag_agentic.models.sse import SSEReader
from rag_agentic.models.stream import (
    Delta,
    StreamAssembler,
    StreamResponse,
    ToolCallDelta,
)


GOOGLE_THINKING_BUDGET = "budget"
GOOGLE_THINKING_LEVEL = "level"
GOOGLE_THINKING_NONE = "none"


@dataclass
class GoogleGenerativeAISettings:
    thinking_mode: str = GOOGLE_THINKING_BUDGET
    thinking_budgets: Mapping[str, int] = field(
        default_factory=lambda: {
            "minimal": 128,
            "low": 2048,
            "medium": 8192,
            "high": 24576,
            "xhigh": 32768,
            "max": 32768,
        }
    )
    include_thoughts: bool = True
    supports_seed: bool = True
    supports_penalty: bool = True
    extra_generation: Mapping[str, Any] = field(default_factory=dict)
    prompt_cache_accounting: bool = True
    api_version_prefix: str = "/v1beta"


_UNSUPPORTED_SCHEMA_KEYS = {
    "$schema", "$id", "$ref", "$defs", "definitions",
    "additionalProperties", "default", "examples", "title",
}
_DEFAULT_IMAGE_MIME = "image/jpeg"
_THOUGHT_SIGNATURE_KEY = "thought_signature"


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _format_json_schema(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    return _compact_json(value)


def _parse_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, bytes):
        try:
            value = value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    return value if isinstance(value, dict) else None


def _sanitize_schema(value: Any) -> Any:
    if isinstance(value, dict):
        output = {
            key: (
                {name: _sanitize_schema(schema) for name, schema in child.items()}
                if key == "properties" and isinstance(child, dict)
                else _sanitize_schema(child)
            )
            for key, child in value.items()
            if key not in _UNSUPPORTED_SCHEMA_KEYS
        }
        types = output.get("type")
        if isinstance(types, list) and len(types) == 2 and "null" in types:
            concrete = types[1] if types[0] == "null" else types[0]
            if isinstance(concrete, str) and concrete != "null":
                output["type"] = concrete
                output["nullable"] = True
        return output
    if isinstance(value, list):
        return [_sanitize_schema(item) for item in value]
    return value


def sanitize_parameters(parameters: Any) -> dict[str, Any] | None:
    schema = _parse_object(parameters)
    return _sanitize_schema(schema) if schema is not None else None


def _decode_tool_result(content: str) -> Any:
    trimmed = content.strip()
    if trimmed.startswith(("{", "[")):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError:
            pass
    return content


def _tool_arguments(arguments: str) -> dict[str, Any]:
    return _parse_object(arguments) or {}


def _signature_from_metadata(metadata: Mapping[str, Any]) -> str:
    value = metadata.get(_THOUGHT_SIGNATURE_KEY)
    if isinstance(value, bytes):
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return ""
    return value if isinstance(value, str) else ""


def _decode_envelope(raw: bytes | str) -> tuple[Any, dict[tuple[int, int], str]]:
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    decoder = json.JSONDecoder()
    raw_arguments: dict[tuple[int, int], str] = {}

    def skip_space(position: int) -> int:
        while position < len(text) and text[position] in " \t\r\n":
            position += 1
        return position

    def parse_value(position: int, path: tuple[Any, ...]):
        position = skip_space(position)
        if position >= len(text):
            raise json.JSONDecodeError("unexpected end of JSON", text, position)
        if text[position] == "{":
            result = {}
            position = skip_space(position + 1)
            if position < len(text) and text[position] == "}":
                return result, position + 1
            while True:
                position = skip_space(position)
                key, position = decoder.raw_decode(text, position)
                if not isinstance(key, str):
                    raise json.JSONDecodeError("object key must be a string", text, position)
                position = skip_space(position)
                if position >= len(text) or text[position] != ":":
                    raise json.JSONDecodeError("expected ':'", text, position)
                value_start = skip_space(position + 1)
                value, position = parse_value(value_start, path + (key,))
                result[key] = value
                if (
                    key == "args" and len(path) == 6
                    and path[0] == "candidates" and path[2] == "content"
                    and path[3] == "parts" and path[5] == "functionCall"
                ):
                    raw_arguments[(path[1], path[4])] = text[value_start:position]
                position = skip_space(position)
                if position < len(text) and text[position] == "}":
                    return result, position + 1
                if position >= len(text) or text[position] != ",":
                    raise json.JSONDecodeError("expected ',' or '}'", text, position)
                position += 1
        elif text[position] == "[":
            result = []
            position = skip_space(position + 1)
            if position < len(text) and text[position] == "]":
                return result, position + 1
            while True:
                value, position = parse_value(position, path + (len(result),))
                result.append(value)
                position = skip_space(position)
                if position < len(text) and text[position] == "]":
                    return result, position + 1
                if position >= len(text) or text[position] != ",":
                    raise json.JSONDecodeError("expected ',' or ']'", text, position)
                position += 1
        return decoder.raw_decode(text, position)

    envelope, end = parse_value(0, ())
    if skip_space(end) != len(text):
        raise json.JSONDecodeError("extra data", text, skip_space(end))
    return envelope, raw_arguments


def _image_part(image_ref: str, image_resolver: StorageImageReader | None) -> dict[str, Any] | None:
    resolved = resolve_image_url_for_llm(image_ref, image_resolver)
    if resolved.startswith("data:"):
        comma = resolved.find(",")
        if comma < 0:
            return None
        header, payload = resolved[5:comma], resolved[comma + 1 :]
        is_base64 = header.endswith(";base64")
        if is_base64:
            header = header[:-7]
        mime_type = header.split(";", 1)[0] or _DEFAULT_IMAGE_MIME
        data = payload if is_base64 else base64.b64encode(unquote_to_bytes(payload)).decode("ascii")
        return {"inlineData": {"mimeType": mime_type, "data": data}}
    extension = urlsplit(resolved).path.rsplit(".", 1)
    content_type = mimetypes.guess_type("." + extension[-1])[0] if len(extension) == 2 else None
    if not content_type or not content_type.startswith("image/"):
        content_type = _DEFAULT_IMAGE_MIME
    return {"fileData": {"mimeType": content_type, "fileUri": resolved}}


def _system_text(message: Message) -> str:
    if not message.multi_content:
        return message.content
    return "\n".join(part.text for part in message.multi_content if part.type == "text" and part.text)


def _user_parts(message: Message, image_resolver: StorageImageReader | None) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if message.multi_content:
        for part in message.multi_content:
            if part.type == "text" and part.text:
                parts.append({"text": part.text})
            elif part.type == "image_url" and part.image_url is not None:
                image = _image_part(part.image_url.url, image_resolver)
                if image is not None:
                    parts.append(image)
    elif message.images:
        parts.extend(
            image for ref in message.images
            if (image := _image_part(ref, image_resolver)) is not None
        )
        parts.append({"text": message.content})
    if not parts:
        parts.append({"text": message.content})
    return parts


def _assistant_parts(message: Message) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if message.content or not message.tool_calls:
        text_part: dict[str, Any] = {"text": message.content}
        signature = signature_for(API.GOOGLE_GENERATIVE_AI, message.reasoning_signature)
        if signature and not message.tool_calls:
            text_part["thoughtSignature"] = signature
        parts.append(text_part)
    for tool_call in message.tool_calls:
        function_call: dict[str, Any] = {
            "name": tool_call.function.name,
            "args": _tool_arguments(tool_call.function.arguments),
        }
        if tool_call.id:
            function_call["id"] = tool_call.id
        part: dict[str, Any] = {"functionCall": function_call}
        signature = _signature_from_metadata(tool_call.provider_metadata)
        if signature:
            part["thoughtSignature"] = signature
        parts.append(part)
    return parts


def _tool_result_part(message: Message, tool_names: Mapping[str, str]) -> dict[str, Any]:
    name = message.name or tool_names.get(message.tool_call_id, "")
    function_response: dict[str, Any] = {
        "name": name,
        "response": {"result": _decode_tool_result(message.content)},
    }
    if message.tool_call_id:
        function_response["id"] = message.tool_call_id
    return {"functionResponse": function_response}


def convert_messages(
    messages: Sequence[Message],
    *,
    image_resolver: StorageImageReader | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    system: list[str] = []
    contents: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    open_tool_batch = -1
    for original in messages:
        message = neutralize_message_special_tokens(original)
        if message.role == "system":
            text = _system_text(message)
            if text:
                system.append(text)
        elif message.role == "assistant":
            for tool_call in message.tool_calls:
                if tool_call.id:
                    tool_names[tool_call.id] = tool_call.function.name
            contents.append({"role": "model", "parts": _assistant_parts(message)})
        elif message.role == "tool":
            part = _tool_result_part(message, tool_names)
            if open_tool_batch >= 0 and open_tool_batch == len(contents) - 1:
                contents[open_tool_batch]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
                open_tool_batch = len(contents) - 1
        else:
            contents.append({"role": "user", "parts": _user_parts(message, image_resolver)})
    return system, contents


def _apply_sampling(generation: dict[str, Any], options: Options, settings: GoogleGenerativeAISettings) -> None:
    if options.isolated:
        generation["temperature"] = 0.0
    elif options.temperature > 0:
        generation["temperature"] = options.temperature
    if options.top_p > 0:
        generation["topP"] = options.top_p
    if options.seed > 0 and settings.supports_seed:
        generation["seed"] = options.seed
    if settings.supports_penalty:
        if options.frequency_penalty > 0:
            generation["frequencyPenalty"] = options.frequency_penalty
        if options.presence_penalty > 0:
            generation["presencePenalty"] = options.presence_penalty


def _apply_tools(body: dict[str, Any], options: Options) -> None:
    if not options.tools:
        return
    declarations = []
    for tool in options.tools:
        declaration = {"name": tool.function.name, "description": tool.function.description}
        schema = sanitize_parameters(tool.function.parameters)
        if schema is not None:
            declaration["parameters"] = schema
        declarations.append(declaration)
    body["tools"] = [{"functionDeclarations": declarations}]
    if not options.tool_choice:
        return
    config: dict[str, Any]
    if options.tool_choice == "auto":
        config = {"mode": "AUTO"}
    elif options.tool_choice == "required":
        config = {"mode": "ANY"}
    elif options.tool_choice == "none":
        config = {"mode": "NONE"}
    else:
        config = {"mode": "ANY", "allowedFunctionNames": [options.tool_choice]}
    body["toolConfig"] = {"functionCallingConfig": config}


def _append_schema_hint(contents: list[dict[str, Any]], format_value: Any) -> None:
    hint = f"\nUse this JSON schema: {_format_json_schema(format_value)}"
    for content in reversed(contents):
        if content["role"] != "user":
            continue
        parts = content["parts"]
        for part in reversed(parts):
            if isinstance(part.get("text"), str):
                part["text"] += hint
                return
        parts.append({"text": hint.lstrip("\n")})
        return


def _thinking_config(
    options: Options,
    settings: GoogleGenerativeAISettings,
    levels: ThinkingLevelMap,
    reasoning: bool,
) -> dict[str, Any] | None:
    level, requested = options.reasoning()
    if not requested or not reasoning:
        return None
    mode = settings.thinking_mode or GOOGLE_THINKING_BUDGET
    if mode == GOOGLE_THINKING_BUDGET:
        if level == REASONING_OFF:
            return {"thinkingBudget": 0} if levels.supports(REASONING_OFF) else None
        if level == REASONING_AUTO:
            return {"thinkingBudget": -1, "includeThoughts": settings.include_thoughts}
        level = levels.clamp(level)
        budget = options.thinking_budget_tokens
        if budget <= 0:
            budget = settings.thinking_budgets.get(level, -1)
        return {"thinkingBudget": budget, "includeThoughts": settings.include_thoughts}
    if mode == GOOGLE_THINKING_LEVEL:
        if level == REASONING_OFF:
            mapped = levels.values.get(REASONING_OFF)
            return {"thinkingLevel": mapped} if mapped else None
        if level == REASONING_AUTO:
            return {"includeThoughts": settings.include_thoughts}
        level = levels.clamp(level)
        if level not in ("minimal", "low", "medium", "high", "xhigh", "max"):
            return {"includeThoughts": settings.include_thoughts}
        return {"thinkingLevel": levels.value(level), "includeThoughts": settings.include_thoughts}
    return None


def build_request_body(
    messages: Sequence[Message],
    options: Options | None,
    *,
    model: str = "",
    settings: GoogleGenerativeAISettings | None = None,
    thinking_levels: ThinkingLevelMap | None = None,
    reasoning: bool = False,
    image_resolver: StorageImageReader | None = None,
) -> dict[str, Any]:
    settings = settings or GoogleGenerativeAISettings()
    thinking_levels = thinking_levels or ThinkingLevelMap()
    system, contents = convert_messages(messages, image_resolver=image_resolver)
    if options is not None and options.runtime_notice:
        contents.append({"role": "user", "parts": [{"text": options.runtime_notice}]})
    body: dict[str, Any] = {"contents": contents}
    if system:
        body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
    generation: dict[str, Any] = {}
    if options is not None:
        _apply_sampling(generation, options, settings)
        budget = options.completion_budget()
        if budget > 0:
            generation["maxOutputTokens"] = budget
        _apply_tools(body, options)
        if options.format:
            generation["responseMimeType"] = "application/json"
            _append_schema_hint(contents, options.format)
        thinking = _thinking_config(options, settings, thinking_levels, reasoning)
        if thinking is not None:
            generation["thinkingConfig"] = thinking
    for key, value in settings.extra_generation.items():
        generation.setdefault(key, value)
    if generation:
        body["generationConfig"] = generation
    return body


def _json_object(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _candidate_parts(candidate: Any, label: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if candidate is None:
        candidate = {}
    if not isinstance(candidate, dict):
        raise ValueError(f"{label}: candidate must be an object")
    content = candidate.get("content") or {}
    if not isinstance(content, dict):
        raise ValueError(f"{label}: candidate.content must be an object")
    parts = content.get("parts") or []
    if not isinstance(parts, list):
        raise ValueError(f"{label}: candidate.content.parts must be an array")
    normalized = []
    for index, value in enumerate(parts):
        if value is None:
            normalized.append({})
            continue
        if not isinstance(value, dict):
            raise ValueError(f"{label}: candidate.content.parts[{index}] must be an object")
        for field_name in ("text", "thoughtSignature"):
            if field_name in value and value[field_name] is not None and not isinstance(value[field_name], str):
                raise ValueError(f"{label}: candidate.content.parts[{index}].{field_name} must be a string")
        if "thought" in value and value["thought"] is not None and type(value["thought"]) is not bool:
            raise ValueError(f"{label}: candidate.content.parts[{index}].thought must be a boolean")
        if value.get("functionCall") is not None and not isinstance(value["functionCall"], dict):
            raise ValueError(f"{label}: candidate.content.parts[{index}].functionCall must be an object")
        function_call = value.get("functionCall")
        if isinstance(function_call, dict):
            for field_name in ("id", "name"):
                if field_name in function_call and function_call[field_name] is not None and not isinstance(function_call[field_name], str):
                    raise ValueError(
                        f"{label}: candidate.content.parts[{index}].functionCall.{field_name} must be a string"
                    )
        normalized.append(value)
    finish_reason = candidate.get("finishReason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError(f"{label}: candidate.finishReason must be a string")
    return candidate, normalized


def _validate_raw_envelope(envelope: Any, label: str) -> None:
    """Match the typed fields decoded by Go's ``json.Unmarshal`` structs.

    The adapter intentionally ignores unknown Gemini fields, as Go does, but
    malformed known fields must fail even when their branch is not selected
    (for example, a malformed second candidate or prompt feedback beside a
    valid candidate).
    """
    if not isinstance(envelope, dict):
        raise ValueError(f"{label}: expected a JSON object")

    def optional_object(parent: Mapping[str, Any], key: str, path: str) -> dict[str, Any] | None:
        value = parent.get(key)
        if value is not None and not isinstance(value, dict):
            raise ValueError(f"{label}: {path} must be an object or null")
        return value

    def optional_string(parent: Mapping[str, Any], key: str, path: str) -> None:
        value = parent.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{label}: {path} must be a string")

    def optional_int(parent: Mapping[str, Any], key: str, path: str) -> None:
        value = parent.get(key)
        if value is not None and (type(value) is not int or not -(1 << 63) <= value < (1 << 63)):
            raise ValueError(f"{label}: {path} must be an integer in Go's 64-bit range")

    error = optional_object(envelope, "error", "error")
    if error is not None:
        optional_int(error, "code", "error.code")
        optional_string(error, "message", "error.message")
        optional_string(error, "status", "error.status")

    feedback = optional_object(envelope, "promptFeedback", "promptFeedback")
    if feedback is not None:
        optional_string(feedback, "blockReason", "promptFeedback.blockReason")

    usage = optional_object(envelope, "usageMetadata", "usageMetadata")
    if usage is not None:
        for field_name in (
            "promptTokenCount", "candidatesTokenCount", "thoughtsTokenCount",
            "toolUsePromptTokenCount", "totalTokenCount", "cachedContentTokenCount",
        ):
            optional_int(usage, field_name, f"usageMetadata.{field_name}")

    candidates = envelope.get("candidates")
    if candidates is not None and not isinstance(candidates, list):
        raise ValueError(f"{label}: candidates must be an array or null")
    for candidate_index, candidate in enumerate(candidates or []):
        path = f"candidates[{candidate_index}]"
        if candidate is None:  # Go accepts null into a value struct as its zero value.
            continue
        if not isinstance(candidate, dict):
            raise ValueError(f"{label}: {path} must be an object")
        optional_string(candidate, "finishReason", f"{path}.finishReason")
        content = optional_object(candidate, "content", f"{path}.content")
        if content is None:
            continue
        optional_string(content, "role", f"{path}.content.role")
        parts = content.get("parts")
        if parts is not None and not isinstance(parts, list):
            raise ValueError(f"{label}: {path}.content.parts must be an array or null")
        for part_index, part in enumerate(parts or []):
            part_path = f"{path}.content.parts[{part_index}]"
            if part is None:  # Also accepted by Go for a value struct slice.
                continue
            if not isinstance(part, dict):
                raise ValueError(f"{label}: {part_path} must be an object")
            optional_string(part, "text", f"{part_path}.text")
            optional_string(part, "thoughtSignature", f"{part_path}.thoughtSignature")
            thought = part.get("thought")
            if thought is not None and type(thought) is not bool:
                raise ValueError(f"{label}: {part_path}.thought must be a boolean")
            function_call = optional_object(part, "functionCall", f"{part_path}.functionCall")
            if function_call is not None:
                optional_string(function_call, "id", f"{part_path}.functionCall.id")
                optional_string(function_call, "name", f"{part_path}.functionCall.name")


def map_finish_reason(reason: str, has_tool_calls: bool = False) -> str:
    if not reason:
        return ""
    if reason == "STOP":
        return "tool_calls" if has_tool_calls else "stop"
    if reason == "MAX_TOKENS":
        return "length"
    if reason in {
        "SAFETY", "RECITATION", "LANGUAGE", "BLOCKLIST", "PROHIBITED_CONTENT",
        "SPII", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT", "IMAGE_RECITATION",
    }:
        return "content_filter"
    return reason.lower()


def _usage(raw: Mapping[str, Any] | None, settings: GoogleGenerativeAISettings) -> TokenUsage:
    raw = raw or {}
    def count(field_name: str) -> int:
        value = raw.get(field_name, 0)
        if value is None:
            return 0
        if type(value) is not int:
            raise ValueError(f"decode response: usageMetadata.{field_name} must be an integer")
        return value

    prompt = count("promptTokenCount") + count("toolUsePromptTokenCount")
    completion = count("candidatesTokenCount") + count("thoughtsTokenCount")
    total = count("totalTokenCount") or prompt + completion
    result = TokenUsage(prompt_tokens=prompt, completion_tokens=completion, total_tokens=total)
    if "cachedContentTokenCount" in raw and raw["cachedContentTokenCount"] is not None:
        cached = raw["cachedContentTokenCount"]
        if type(cached) is not int:
            raise ValueError(
                "decode response: usageMetadata.cachedContentTokenCount must be an integer"
            )
        result.set_prompt_cache_usage(cached, 0, max(0, prompt - cached), True)
    elif settings.prompt_cache_accounting:
        result.set_prompt_cache_usage(0, 0, 0, False)
    else:
        result.mark_prompt_cache_unsupported()
    return result


def _tool_call(
    part: Mapping[str, Any],
    *,
    compact_arguments: bool = False,
    raw_arguments: str | None = None,
) -> LLMToolCall:
    function_call = _json_object(part.get("functionCall")) or {}
    arguments = _json_object(function_call.get("args")) or {}
    metadata: dict[str, Any] = {}
    if isinstance(part.get("thoughtSignature"), str) and part["thoughtSignature"]:
        metadata[_THOUGHT_SIGNATURE_KEY] = _compact_json(part["thoughtSignature"]).encode("utf-8")
    return LLMToolCall(
        id=str(function_call.get("id") or "call_" + secrets.token_hex(6)),
        type="function",
        function=FunctionCall(
            name=str(function_call.get("name", "")),
            arguments=(
                raw_arguments
                if raw_arguments not in (None, "", "null")
                else json.dumps(
                    arguments,
                    ensure_ascii=False,
                    separators=(",", ":") if compact_arguments else None,
                )
            ),
        ),
        provider_metadata=metadata,
    )


def parse_response(raw: bytes | str, *, settings: GoogleGenerativeAISettings | None = None) -> ChatResponse:
    settings = settings or GoogleGenerativeAISettings()
    try:
        envelope, raw_arguments = _decode_envelope(raw)
    except (json.JSONDecodeError, UnicodeDecodeError, TypeError) as exc:
        raise ValueError(f"decode response: {exc}") from exc
    _validate_raw_envelope(envelope, "decode response")
    error_payload = envelope.get("error")
    if error_payload is not None and not isinstance(error_payload, dict):
        raise ValueError("decode response: error must be an object or null")
    error = _json_object(error_payload)
    if error is not None and error.get("message") is not None and not isinstance(error["message"], str):
        raise ValueError("decode response: error.message must be a string")
    if error and error.get("message"):
        raise RuntimeError(f"API error: {error['message']}")
    candidates = envelope.get("candidates") or []
    if not isinstance(candidates, list):
        raise ValueError("decode response: candidates must be an array")
    if not candidates:
        feedback_payload = envelope.get("promptFeedback")
        if feedback_payload is not None and not isinstance(feedback_payload, dict):
            raise ValueError("decode response: promptFeedback must be an object or null")
        feedback = _json_object(feedback_payload) or {}
        if feedback.get("blockReason") is not None and not isinstance(feedback["blockReason"], str):
            raise ValueError("decode response: promptFeedback.blockReason must be a string")
        if feedback.get("blockReason"):
            raise RuntimeError(f"blocked: {feedback['blockReason']}")
        raise RuntimeError("no response from API")
    candidate, parts = _candidate_parts(candidates[0], "decode response")
    answers: list[str] = []
    thoughts: list[str] = []
    calls: list[LLMToolCall] = []
    signature = ""
    for part_index, part in enumerate(parts):
        thought_signature = part.get("thoughtSignature")
        if thought_signature:
            signature = tag_signature(API.GOOGLE_GENERATIVE_AI, str(thought_signature))
        if _json_object(part.get("functionCall")) is not None:
            calls.append(
                _tool_call(part, raw_arguments=raw_arguments.get((0, part_index)))
            )
        elif part.get("thought"):
            thoughts.append(str(part.get("text", "")))
        else:
            answers.append(str(part.get("text", "")))
    usage_payload = envelope.get("usageMetadata")
    if usage_payload is not None and not isinstance(usage_payload, dict):
        raise ValueError("decode response: usageMetadata must be an object or null")
    return ChatResponse(
        content="".join(answers),
        reasoning_content="".join(thoughts),
        reasoning_signature=signature,
        tool_calls=calls,
        finish_reason=map_finish_reason(str(candidate.get("finishReason", "")), bool(calls)),
        usage=_usage(usage_payload, settings),
    )


def process_stream(
    reader: BinaryIO,
    *,
    model: str = "",
    settings: GoogleGenerativeAISettings | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    on_packet=None,
) -> Iterator[StreamResponse]:
    settings = settings or GoogleGenerativeAISettings()
    assembler = StreamAssembler(model, is_cancelled=is_cancelled)
    sse = SSEReader(reader)
    tool_index = 0
    while not assembler.aborted:
        try:
            event = sse.read_event()
        except EOFError:
            yield from assembler.end_at_eof()
            return
        except Exception as exc:
            yield from assembler.fail(exc)
            return
        if event.done:
            yield from assembler.end()
            return
        if not event.data:
            continue
        if on_packet is not None:
            on_packet(event.data)
        try:
            envelope, raw_arguments = _decode_envelope(event.data)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            yield from assembler.fail(ValueError(f"decode stream chunk: {exc}"))
            return
        if not isinstance(envelope, dict):
            yield from assembler.fail(ValueError("decode stream chunk: expected a JSON object"))
            return
        try:
            _validate_raw_envelope(envelope, "decode stream chunk")
        except ValueError as exc:
            yield from assembler.fail(exc)
            return
        error_payload = envelope.get("error")
        if error_payload is not None and not isinstance(error_payload, dict):
            yield from assembler.fail(
                ValueError("decode stream chunk: error must be an object or null")
            )
            return
        error = _json_object(error_payload)
        if error is not None and error.get("message") is not None and not isinstance(error["message"], str):
            yield from assembler.fail(ValueError("decode stream chunk: error.message must be a string"))
            return
        if error and error.get("message"):
            yield from assembler.fail(RuntimeError(f"API stream error: {error['message']}"))
            return
        raw_usage = envelope.get("usageMetadata")
        if raw_usage is not None and not isinstance(raw_usage, dict):
            yield from assembler.fail(
                ValueError("decode stream chunk: usageMetadata must be an object or null")
            )
            return
        usage = _json_object(raw_usage)
        if usage is not None:
            try:
                assembler.set_usage(_usage(usage, settings))
            except ValueError as exc:
                yield from assembler.fail(exc)
                return
        candidates = envelope.get("candidates") or []
        if not isinstance(candidates, list):
            yield from assembler.fail(ValueError("decode stream chunk: candidates must be an array"))
            return
        if not candidates:
            feedback_payload = envelope.get("promptFeedback")
            if feedback_payload is not None and not isinstance(feedback_payload, dict):
                yield from assembler.fail(
                    ValueError("decode stream chunk: promptFeedback must be an object or null")
                )
                return
            feedback = _json_object(feedback_payload) or {}
            if feedback.get("blockReason") is not None and not isinstance(feedback["blockReason"], str):
                yield from assembler.fail(
                    ValueError("decode stream chunk: promptFeedback.blockReason must be a string")
                )
                return
            if feedback.get("blockReason"):
                yield from assembler.fail(RuntimeError(f"blocked: {feedback['blockReason']}"))
                return
            continue
        try:
            candidate, parts = _candidate_parts(candidates[0], "decode stream chunk")
        except ValueError as exc:
            yield from assembler.fail(exc)
            return
        answer: list[str] = []
        thoughts: list[str] = []
        tool_parts = []
        for part_index, part in enumerate(parts):
            if part.get("thoughtSignature"):
                assembler.reasoning_signature = tag_signature(
                    API.GOOGLE_GENERATIVE_AI, str(part["thoughtSignature"])
                )
            if _json_object(part.get("functionCall")) is not None:
                tool_parts.append((part_index, part))
            elif part.get("thought"):
                thoughts.append(str(part.get("text", "")))
            else:
                answer.append(str(part.get("text", "")))
        if thoughts or answer:
            yield from assembler.process(Delta(reasoning="".join(thoughts), content="".join(answer)))
        for part_index, part in tool_parts:
            call = _tool_call(
                part,
                compact_arguments=True,
                raw_arguments=raw_arguments.get((0, part_index)),
            )
            index = tool_index
            tool_index += 1
            yield from assembler.process(
                Delta(
                    tool_calls=[
                        ToolCallDelta(
                            index=index,
                            id=call.id,
                            type=call.type,
                            name=call.function.name,
                        )
                    ]
                )
            )
            if call.provider_metadata:
                assembler.set_tool_call_metadata(index, call.provider_metadata)
            yield from assembler.process(
                Delta(
                    tool_calls=[
                        ToolCallDelta(index=index, arguments=call.function.arguments)
                    ]
                )
            )
        finish_reason = candidate.get("finishReason", "")
        if finish_reason:
            yield from assembler.process(Delta(finish_reason=map_finish_reason(str(finish_reason), tool_index > 0)))
