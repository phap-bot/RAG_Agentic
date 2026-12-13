"""Validated ask-user prompt and answer contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping


ASK_USER_MAX_QUESTION_LEN = 2000
ASK_USER_MAX_OPTIONS = 10
ASK_USER_MAX_OPTION_LEN = 200
ASK_USER_MAX_FIELDS = 8
ASK_USER_MAX_NAME_LEN = 64
ASK_USER_MAX_TEXT_LEN = 4000

ASK_USER_FIELD_TEXT = "text"
ASK_USER_FIELD_NUMBER = "number"
ASK_USER_FIELD_SELECT = "select"
ASK_USER_FIELD_MULTISELECT = "multiselect"


@dataclass
class AskUserField:
    name: str
    type: str
    label: str = ""
    required: bool = False
    options: list[str] = field(default_factory=list)

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"name": self.name, "type": self.type}
        if self.label:
            wire["label"] = self.label
        if self.required:
            wire["required"] = True
        if self.options:
            wire["options"] = list(self.options)
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AskUserField:
        name = _string(value, "name")
        field_type = _string(value, "type")
        label = _string(value, "label")
        required = value.get("required", False)
        options = value.get("options", [])
        if type(required) is not bool or not isinstance(options, list) or any(not isinstance(x, str) for x in options):
            raise ValueError("invalid ask-user field shape")
        return cls(name=name, type=field_type, label=label, required=required, options=list(options))


@dataclass
class AskUserPromptRequest:
    question: str
    options: list[str] = field(default_factory=list)
    multi_select: bool = False
    fields: list[AskUserField] = field(default_factory=list)
    allow_free_text: bool = False

    @property
    def free_text_only(self) -> bool:
        return not self.options and not self.fields

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {"question": self.question}
        if self.options:
            wire["options"] = list(self.options)
        if self.multi_select:
            wire["multi_select"] = True
        if self.fields:
            wire["fields"] = [item.to_wire() for item in self.fields]
        if self.allow_free_text:
            wire["allow_free_text"] = True
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AskUserPromptRequest:
        options = value.get("options", [])
        fields = value.get("fields", [])
        multi_select = value.get("multi_select", False)
        allow_free_text = value.get("allow_free_text", False)
        if not isinstance(options, list) or any(not isinstance(x, str) for x in options):
            raise ValueError("options must be a list of strings")
        if not isinstance(fields, list) or any(not isinstance(x, Mapping) for x in fields):
            raise ValueError("fields must be a list of objects")
        if type(multi_select) is not bool or type(allow_free_text) is not bool:
            raise ValueError("ask-user flags must be booleans")
        return cls(
            question=_string(value, "question"),
            options=list(options),
            multi_select=multi_select,
            fields=[AskUserField.from_wire(item) for item in fields],
            allow_free_text=allow_free_text,
        )

    def validate(self) -> None:
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("question is required")
        if len(self.question) > ASK_USER_MAX_QUESTION_LEN:
            raise ValueError(f"question exceeds {ASK_USER_MAX_QUESTION_LEN} characters")
        if self.options and self.fields:
            raise ValueError("use either options or fields, not both")
        _validate_options(self.options)
        if len(self.fields) > ASK_USER_MAX_FIELDS:
            raise ValueError(f"at most {ASK_USER_MAX_FIELDS} fields")
        names: set[str] = set()
        for index, item in enumerate(self.fields):
            item.name = item.name.strip()
            if not item.name or len(item.name) > ASK_USER_MAX_NAME_LEN:
                raise ValueError(f"field {index} needs a name of at most {ASK_USER_MAX_NAME_LEN} characters")
            if item.name in names:
                raise ValueError(f"duplicate field {item.name!r}")
            names.add(item.name)
            if len(item.label) > ASK_USER_MAX_OPTION_LEN:
                raise ValueError(f"label of field {item.name!r} exceeds {ASK_USER_MAX_OPTION_LEN} characters")
            if item.type in (ASK_USER_FIELD_TEXT, ASK_USER_FIELD_NUMBER):
                if item.options:
                    raise ValueError(f"field {item.name!r} of type {item.type} takes no options")
            elif item.type in (ASK_USER_FIELD_SELECT, ASK_USER_FIELD_MULTISELECT):
                if not item.options:
                    raise ValueError(f"field {item.name!r} needs options")
                _validate_options(item.options, prefix=f"field {item.name!r}: ")
            else:
                raise ValueError(f"field {item.name!r} has unsupported type {item.type!r}")

    def validate_answer(self, answer: AskUserPromptResponse) -> None:
        if answer.declined:
            if answer.selected or answer.values or answer.text:
                raise ValueError("a declined answer carries no content")
            return
        if len(answer.text) > ASK_USER_MAX_TEXT_LEN:
            raise ValueError(f"text exceeds {ASK_USER_MAX_TEXT_LEN} characters")
        has_text = bool(answer.text.strip())
        if has_text and not self.allow_free_text and not self.free_text_only:
            raise ValueError("this question does not accept free text")
        if answer.selected and not self.options:
            raise ValueError("this question has no options")
        _check_choices(answer.selected, self.options, self.multi_select)
        if answer.values and not self.fields:
            raise ValueError("this question has no fields")
        fields = {item.name: item for item in self.fields}
        for name, value in answer.values.items():
            item = fields.get(name)
            if item is None:
                raise ValueError(f"unknown field {name!r}")
            _check_field_value(item, value)
        for item in self.fields:
            if item.required and (item.name not in answer.values or _is_empty_answer(answer.values[item.name])):
                raise ValueError(f'field "{item.name}" is required')
        if self.free_text_only:
            if not has_text:
                raise ValueError("an answer is required")
        elif self.options and not answer.selected and not has_text:
            raise ValueError("choose an option")


@dataclass
class AskUserPromptResponse:
    selected: list[str] = field(default_factory=list)
    values: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    declined: bool = False

    def to_wire(self) -> dict[str, Any]:
        wire: dict[str, Any] = {}
        if self.selected:
            wire["selected"] = list(self.selected)
        if self.values:
            wire["values"] = dict(self.values)
        if self.text:
            wire["text"] = self.text
        if self.declined:
            wire["declined"] = True
        return wire

    @classmethod
    def from_wire(cls, value: Mapping[str, Any]) -> AskUserPromptResponse:
        unknown = value.keys() - {"selected", "values", "text", "declined"}
        if unknown:
            raise ValueError(f"unknown field {sorted(unknown)[0]!r}")
        selected = value.get("selected", [])
        values = value.get("values", {})
        text = value.get("text", "")
        declined = value.get("declined", False)
        if not isinstance(selected, list) or any(not isinstance(x, str) for x in selected):
            raise ValueError("selected must be a list of strings")
        if not isinstance(values, Mapping) or not isinstance(text, str) or type(declined) is not bool:
            raise ValueError("invalid ask-user answer shape")
        return cls(list(selected), dict(values), text, declined)


def validate_ask_user_response(request: Any, response: Any) -> None:
    try:
        question = AskUserPromptRequest.from_wire(request)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"unreadable question: {exc}") from exc
    answer = AskUserPromptResponse.from_wire(response) if isinstance(response, Mapping) else None
    if answer is None:
        raise ValueError("answer must be a JSON object")
    question.validate_answer(answer)


def _validate_options(options: list[str], *, prefix: str = "") -> None:
    if len(options) > ASK_USER_MAX_OPTIONS:
        raise ValueError(f"{prefix}at most {ASK_USER_MAX_OPTIONS} options")
    seen: set[str] = set()
    for option in options:
        trimmed = option.strip()
        if trimmed.startswith("["):
            inner = trimmed[1:].strip()
            if inner.startswith('"') or inner == "]":
                raise ValueError(
                    prefix + 'options must contain one choice per string, not an encoded array; '
                    'use "options": ["first choice", "second choice"]'
                )
        if not trimmed or len(option) > ASK_USER_MAX_OPTION_LEN:
            raise ValueError(f"{prefix}options must be non-empty and at most {ASK_USER_MAX_OPTION_LEN} characters")
        if option in seen:
            raise ValueError(f"{prefix}duplicate option {option!r}")
        seen.add(option)


def _check_choices(selected: list[str], options: list[str], multi_select: bool) -> None:
    if not multi_select and len(selected) > 1:
        raise ValueError("only one option may be chosen")
    allowed = set(options)
    seen: set[str] = set()
    for option in selected:
        if option not in allowed:
            raise ValueError(f"{option!r} is not an option")
        if option in seen:
            raise ValueError(f"{option!r} chosen twice")
        seen.add(option)


def _check_field_value(item: AskUserField, value: Any) -> None:
    if item.type == ASK_USER_FIELD_TEXT:
        if not isinstance(value, str):
            raise ValueError(f"field {item.name!r} expects text")
        if len(value) > ASK_USER_MAX_TEXT_LEN:
            raise ValueError(f"field {item.name!r} exceeds {ASK_USER_MAX_TEXT_LEN} characters")
    elif item.type == ASK_USER_FIELD_NUMBER:
        try:
            is_number = not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)
        except OverflowError:
            is_number = False
        if not is_number:
            raise ValueError(f"field {item.name!r} expects a number")
    elif item.type == ASK_USER_FIELD_SELECT:
        if not isinstance(value, str):
            raise ValueError(f"field {item.name!r} expects one option")
        if value:
            _check_choices([value], item.options, False)
    elif item.type == ASK_USER_FIELD_MULTISELECT:
        if not isinstance(value, list) or any(not isinstance(entry, str) for entry in value):
            raise ValueError(f"field {item.name!r} expects a list of options")
        _check_choices(value, item.options, True)


def _is_empty_answer(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, list):
        return not value
    return False


def _string(value: Mapping[str, Any], name: str) -> str:
    item = value.get(name, "")
    if not isinstance(item, str):
        raise ValueError(f"{name} must be a string")
    return item
