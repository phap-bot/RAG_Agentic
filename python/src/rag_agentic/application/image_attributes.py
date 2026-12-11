"""Image observation vocabulary, response parsing, and OCR policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class AttributeType(str, Enum):
    EXTENT = "extent"
    PRESENCE = "presence"


class AttributeInjection(str, Enum):
    ALWAYS = "always"
    ON_DEMAND = "on_demand"


@dataclass(frozen=True, slots=True)
class AttributeValue:
    value: str
    label: str
    description: str


@dataclass(frozen=True, slots=True)
class AttributeSpec:
    name: str
    type: AttributeType
    values: tuple[AttributeValue, ...]
    question: str
    label: str
    description: str
    consumers: tuple[str, ...] = ()
    internal: bool = False
    inject: AttributeInjection = AttributeInjection.ALWAYS

    def wants_injection(self, on_demand_consumers_active: bool) -> bool:
        return self.inject is not AttributeInjection.ON_DEMAND or on_demand_consumers_active


IMAGE_ATTR_REGISTRY = (
    AttributeSpec(
        name="contain.text",
        type=AttributeType.EXTENT,
        values=(
            AttributeValue("none", "None", "no text at all"),
            AttributeValue("sparse", "Sparse", "a few words — a logo, a road sign, a single label"),
            AttributeValue("block", "Block", "a block of body text: screenshot, table, document page"),
        ),
        question=(
            "How much body text does the image carry? Answer exactly one of: none (no text), "
            "sparse (a few words such as a logo or a road sign), block (a block of body text "
            "such as a screenshot, table, or document page)."
        ),
        label="Text in the image",
        description=(
            "How much body text the picture itself carries. Decides whether reading its text "
            "is worth a separate OCR pass."
        ),
        consumers=("ocr",),
    ),
    AttributeSpec(
        name="contain.data_visual",
        type=AttributeType.PRESENCE,
        values=(
            AttributeValue("true", "Yes", "a chart, graph or diagram with plotted values"),
            AttributeValue("false", "No", "a photo, drawing, icon or decoration"),
        ),
        question=(
            "Does the image present quantitative data as a chart, graph, diagram, or infographic "
            "(axis labels, legends, plotted values)? Answer exactly one of: true, false."
        ),
        label="Data visual",
        description=(
            "Whether the picture conveys data as a chart, graph, diagram or infographic. Such "
            "images keep their labels on the OCR path even when the text looks sparse."
        ),
        consumers=("ocr",),
    ),
    AttributeSpec(
        name="layout.margin",
        type=AttributeType.EXTENT,
        values=(
            AttributeValue("none", "None", "the text reaches the edges; almost no background"),
            AttributeValue("small", "Small", "a thin band of background or whitespace"),
            AttributeValue("large", "Large", "plenty of non-text area: a desk, a room, a mostly empty page"),
        ),
        question=(
            "How much of the frame is NOT the document itself — background, desk, or empty space "
            "around the text? Answer exactly one of: none (text reaches the edges), small (a thin "
            "border), large (a substantial non-text area such as a desk or a page photographed with "
            "its surroundings)."
        ),
        label="Non-text area",
        description=(
            "How much background surrounds the content. Large margins mean the page can be cropped "
            "tighter before OCR reads it."
        ),
        consumers=("preprocess",),
        internal=True,
        inject=AttributeInjection.ON_DEMAND,
    ),
    AttributeSpec(
        name="layout.upright",
        type=AttributeType.PRESENCE,
        values=(
            AttributeValue("true", "Upright", "text reads in its normal orientation"),
            AttributeValue("false", "Rotated", "text is turned, tilted or upside down"),
        ),
        question=(
            "Is the text in the image upright — that is, in its normal reading orientation? Text "
            "that is rotated a quarter turn, tilted by the camera, or upside down counts as false. "
            "Answer exactly one of: true, false."
        ),
        label="Text orientation",
        description=(
            "Whether the text reads the right way up. A rotated or upside-down page is worth "
            "straightening before OCR reads it."
        ),
        consumers=("preprocess",),
        internal=True,
        inject=AttributeInjection.ON_DEMAND,
    ),
)

IMAGE_ATTR_SCHEMA_VERSION = "attrs/2"
IMAGE_ATTR_PROMPT_VERSION = "observe/1"


@dataclass(frozen=True, slots=True)
class ImageAttrSource:
    schema: str = ""
    prompt: str = ""
    custom: bool = False


@dataclass(slots=True)
class ImageAttrs:
    schema: str = ""
    source: ImageAttrSource = field(default_factory=ImageAttrSource)
    attributes: dict[str, Any] = field(default_factory=dict)

    def observed(self, name: str) -> bool:
        return name in self.attributes

    def text_extent(self) -> str:
        value = self.attributes.get("contain.text")
        return value if isinstance(value, str) else ""

    def margin(self) -> str:
        value = self.attributes.get("layout.margin")
        return value if isinstance(value, str) else ""

    def upright(self) -> tuple[bool, bool]:
        value = self.attributes.get("layout.upright")
        return (value, True) if isinstance(value, bool) else (False, False)

    def data_visual(self) -> bool:
        value = self.attributes.get("contain.data_visual")
        return value if isinstance(value, bool) else False


@dataclass(frozen=True, slots=True)
class AttributeObservation:
    attrs: ImageAttrs
    description: str
    observed: bool


@dataclass(frozen=True, slots=True)
class ImageAttrCondition:
    prop: str
    is_value: str


@dataclass(frozen=True, slots=True)
class ImageOCRAction:
    on: tuple[ImageAttrCondition, ...] = ()


@dataclass(frozen=True, slots=True)
class ImageActionsConfig:
    ocr: ImageOCRAction = field(default_factory=ImageOCRAction)


def injected_image_attr_names(on_demand_consumers_active: bool) -> list[str]:
    return [
        spec.name
        for spec in IMAGE_ATTR_REGISTRY
        if spec.wants_injection(on_demand_consumers_active)
    ]


def parse_image_attrs_response(raw: str) -> tuple[AttributeObservation, bool]:
    attrs = ImageAttrs(
        schema=IMAGE_ATTR_SCHEMA_VERSION,
        source=ImageAttrSource(
            schema=IMAGE_ATTR_SCHEMA_VERSION,
            prompt=IMAGE_ATTR_PROMPT_VERSION,
        ),
    )
    seen: set[str] = set()
    descriptions: list[str] = []
    for line in raw.split("\n"):
        trimmed = line.lstrip("*_#- \t")
        if ":" in trimmed:
            key, value = trimmed.split(":", 1)
            key, value = key.strip(), value.strip()
            if key:
                spec = _lookup_attribute_spec(key)
                if spec is not None:
                    usable, coerced = _coerce_attribute_value(spec, value)
                    if usable:
                        attrs.attributes[spec.name] = coerced
                        seen.add(spec.name)
                    continue
                if key.casefold() == "description":
                    descriptions.append(value)
                    continue
        if trimmed.casefold() == "description":
            continue
        if trimmed:
            descriptions.append(trimmed)
    joined = " ".join(descriptions).strip().lstrip("-*# ").strip()
    return AttributeObservation(attrs=attrs, description=joined, observed=bool(seen)), bool(joined)


def _lookup_attribute_spec(key: str) -> AttributeSpec | None:
    normalized = key.strip().lower().replace(" ", "_").replace("-", "_")
    normalized = normalized.replace("*", "").replace("#", "")
    for spec in IMAGE_ATTR_REGISTRY:
        if spec.name == normalized or spec.name.replace(".", "_") == normalized:
            return spec
    return None


def _coerce_attribute_value(spec: AttributeSpec, raw: str) -> tuple[bool, Any]:
    value = raw.strip().lower().replace("*", "").replace("#", "")
    if spec.type is AttributeType.EXTENT:
        for allowed in spec.values:
            if value == allowed.value:
                return True, allowed.value
    elif spec.type is AttributeType.PRESENCE:
        if value == "true":
            return True, True
        if value == "false":
            return True, False
    return False, None


def default_image_actions() -> ImageActionsConfig:
    return ImageActionsConfig(
        ocr=ImageOCRAction(
            on=(
                ImageAttrCondition("contain.text", "block"),
                ImageAttrCondition("contain.data_visual", "true"),
            )
        )
    )


def _coerce_image_actions(value: ImageActionsConfig | Mapping[str, Any]) -> ImageActionsConfig:
    if isinstance(value, ImageActionsConfig):
        return value
    ocr = value.get("ocr") or {}
    conditions = ocr.get("on") or []
    return ImageActionsConfig(
        ocr=ImageOCRAction(
            on=tuple(
                ImageAttrCondition(str(item.get("prop", "")), str(item.get("is", "")))
                for item in conditions
                if isinstance(item, Mapping)
            )
        )
    )


def merge_image_actions(
    custom: ImageActionsConfig | Mapping[str, Any],
) -> ImageActionsConfig:
    defaults = default_image_actions()
    custom_actions = _coerce_image_actions(custom)
    return (
        ImageActionsConfig(ocr=custom_actions.ocr)
        if custom_actions.ocr.on
        else defaults
    )


def resolve_image_actions(
    value: ImageActionsConfig | Mapping[str, Any] | None,
) -> ImageActionsConfig:
    if value is None:
        return default_image_actions()
    return merge_image_actions(value)


def decide_ocr(
    attrs: ImageAttrs,
    actions: ImageActionsConfig | Mapping[str, Any],
    on_unobserved: bool,
) -> bool:
    policy = _coerce_image_actions(actions)
    if not policy.ocr.on:
        policy = default_image_actions()
    incomplete = False
    for condition in policy.ocr.on:
        if condition.prop not in attrs.attributes:
            incomplete = True
            continue
        value = attrs.attributes[condition.prop]
        if value is None:
            rendered = "<nil>"
        elif isinstance(value, bool):
            rendered = "true" if value else "false"
        else:
            rendered = str(value)
        if rendered == condition.is_value:
            return True
    return on_unobserved if incomplete else False
