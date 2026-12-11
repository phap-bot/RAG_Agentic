import pytest

from rag_agentic.application.image_attributes import (
    IMAGE_ATTR_REGISTRY,
    ImageActionsConfig,
    ImageAttrCondition,
    ImageAttrs,
    ImageOCRAction,
    decide_ocr,
    default_image_actions,
    injected_image_attr_names,
    merge_image_actions,
    parse_image_attrs_response,
    resolve_image_actions,
)


def test_registry_injects_always_attributes_and_on_demand_when_enabled():
    assert [item.name for item in IMAGE_ATTR_REGISTRY] == [
        "contain.text", "contain.data_visual", "layout.margin", "layout.upright"
    ]
    assert injected_image_attr_names(False) == ["contain.text", "contain.data_visual"]
    assert injected_image_attr_names(True) == [
        "contain.text", "contain.data_visual", "layout.margin", "layout.upright"
    ]
    assert all(item.label and item.description for item in IMAGE_ATTR_REGISTRY)
    assert all(value.label and value.description for item in IMAGE_ATTR_REGISTRY for value in item.values)


def test_observation_parser_coerces_values_without_inventing_missing_attributes():
    observation, has_description = parse_image_attrs_response(
        "**CONTAIN_TEXT**: **Sparse**\ncontain-data_visual: false\n"
        "layout.margin: large\nDESCRIPTION: A logo."
    )

    assert has_description is True
    assert observation.observed is True
    assert observation.description == "A logo."
    assert observation.attrs.schema == "attrs/2"
    assert observation.attrs.source.prompt == "observe/1"
    assert observation.attrs.attributes == {
        "contain.text": "sparse",
        "contain.data_visual": False,
        "layout.margin": "large",
    }


def test_observation_parser_preserves_prose_but_marks_attributes_unobserved():
    observation, has_description = parse_image_attrs_response("- A wiring diagram.\n")

    assert has_description is True
    assert observation.description == "A wiring diagram."
    assert observation.observed is False
    assert observation.attrs.attributes == {}


def test_observation_parser_keeps_attribute_only_answer_without_caption():
    observation, has_description = parse_image_attrs_response(
        "contain.text: block\ncontain.data_visual: true"
    )

    assert has_description is False
    assert observation.observed is True
    assert observation.attrs.attributes["contain.text"] == "block"


def test_image_attributes_distinguishes_negative_values_from_missing_values():
    attrs = ImageAttrs(
        attributes={
            "contain.text": "none",
            "contain.data_visual": False,
            "layout.margin": "large",
            "layout.upright": False,
        }
    )

    assert attrs.observed("contain.data_visual") is True
    assert attrs.data_visual() is False
    assert attrs.text_extent() == "none"
    assert attrs.margin() == "large"
    assert attrs.upright() == (False, True)
    assert ImageAttrs().upright() == (False, False)


@pytest.mark.parametrize(
    ("raw", "has_description"),
    [("", False), ("contain.text: maybe\nDESCRIPTION: x", True)],
)
def test_observation_parser_does_not_mark_empty_or_invalid_output_observed(raw, has_description):
    observation, got_description = parse_image_attrs_response(raw)

    assert got_description is has_description
    assert observation.observed is False
    assert observation.attrs.attributes == {}


def test_ocr_decision_uses_default_policy_and_unobserved_fallback():
    policy = default_image_actions()
    assert decide_ocr(
        ImageAttrs(attributes={"contain.text": "block", "contain.data_visual": False}),
        policy,
        on_unobserved=False,
    ) is True
    assert decide_ocr(
        ImageAttrs(attributes={"contain.text": "sparse", "contain.data_visual": True}),
        policy,
        on_unobserved=False,
    ) is True
    assert decide_ocr(
        ImageAttrs(attributes={"contain.text": "none", "contain.data_visual": False}),
        policy,
        on_unobserved=True,
    ) is False
    assert decide_ocr(ImageAttrs(attributes={"contain.text": "none"}), policy, True) is True
    assert decide_ocr(ImageAttrs(), policy, False) is False


def test_custom_ocr_conditions_replace_defaults_but_empty_uses_default():
    custom = ImageActionsConfig(
        ocr=ImageOCRAction(on=[ImageAttrCondition("contain.text", "sparse")])
    )
    merged = merge_image_actions(custom)

    assert merged.ocr.on == [ImageAttrCondition("contain.text", "sparse")]
    assert resolve_image_actions(None) == default_image_actions()
    assert merge_image_actions(ImageActionsConfig()) == default_image_actions()
