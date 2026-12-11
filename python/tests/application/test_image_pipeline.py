from rag_agentic.application.image_pipeline import (
    broken_image_pipeline_rules,
    list_image_pipelines,
    resolve_image_pipeline_id,
    run_default_image_pipeline,
    run_smart_ocr_pipeline,
    smart_ocr_pipeline_spec,
)


def test_pipeline_registry_lists_default_and_smartocr_with_manual_rule():
    specs = list_image_pipelines()

    assert [spec["id"] for spec in specs] == ["default", "smartocr"]
    default = specs[0]
    assert default["name"] == "Manual: pick the parsing actions"
    assert [field["key"] for field in default["fields"]] == [
        "caption_enabled",
        "ocr_enabled",
        "caption.thinking_enabled",
        "ocr.thinking_enabled",
        "note_actions",
    ]
    assert default["rules"] == [{
        "at_least_one": ["caption_enabled", "ocr_enabled"],
        "message_key": "imagePipeline.errors.noActionEnabled",
    }]
    assert "rules" not in specs[1]


def test_pipeline_selector_preserves_legacy_ids_and_falls_back_for_unknown_ids():
    assert resolve_image_pipeline_id(" smartocr ") == "smartocr"
    assert resolve_image_pipeline_id("caption_ocr") == "default"
    assert resolve_image_pipeline_id("ob_cap_ocr") == "smartocr"
    assert resolve_image_pipeline_id("removed", attrs_enabled=True) == "smartocr"
    assert resolve_image_pipeline_id("removed") == "default"
    assert resolve_image_pipeline_id("", attrs_enabled=True) == "smartocr"


def test_pipeline_rules_use_runtime_defaults_scoped_values_and_go_bool_coercion():
    assert broken_image_pipeline_rules("", {}) == []
    assert broken_image_pipeline_rules("default", {
        "default.caption_enabled": False,
        "default.ocr_enabled": False,
    }) == [{
        "message_key": "imagePipeline.errors.noActionEnabled",
        "field": "caption_enabled",
    }]
    assert broken_image_pipeline_rules("caption_ocr", {
        "default.caption_enabled": "false",
        "default.ocr_enabled": "1",
    }) == []
    assert broken_image_pipeline_rules("default", {
        "smartocr.caption_enabled": False,
        "caption_enabled": False,
        "default.caption_enabled": None,
        "default.ocr_enabled": False,
    }) == []
    assert broken_image_pipeline_rules("future_pipeline", {
        "default.caption_enabled": False,
        "default.ocr_enabled": False,
    }) == [{
        "message_key": "imagePipeline.errors.noActionEnabled",
        "field": "caption_enabled",
    }]


class FakeVLM:
    def __init__(self, observation, ocr):
        self.observation = observation
        self.ocr = ocr
        self.calls = []

    def predict(self, image_bytes, prompt, options=None, *, cancellation_event=None):
        from rag_agentic.models.chat_langfuse import _llm_call_metadata

        self.calls.append((image_bytes, prompt, options, cancellation_event, _llm_call_metadata.get()))
        if "OCR assistant" in prompt or "scanned PDF document" in prompt:
            if isinstance(self.ocr, Exception):
                raise self.ocr
            return self.ocr
        if isinstance(self.observation, Exception):
            raise self.observation
        return self.observation


class FakePreprocessor:
    def __init__(self, result=(b"rectified", False), error=None):
        self.result = result
        self.error = error
        self.calls = []

    def preprocess_image(self, image, *, timeout=None):
        self.calls.append((image, timeout))
        if self.error:
            raise self.error
        return self.result


def test_default_pipeline_runs_caption_then_ocr_and_keeps_business_rules_out_of_ocr():
    model = FakeVLM("  A dashboard with three alerts.  ", "Alert 17: pressure low")
    result = run_default_image_pipeline(
        model,
        b"original",
        image_source_type="image",
        params={
            "default.caption.thinking_enabled": True,
            "default.ocr.thinking_enabled": False,
        },
        description_language="en-US",
        custom_instructions="Mention the most important alert.",
    )

    assert result.trace["actions"] == ["caption", "ocr"]
    assert result.caption == "A dashboard with three alerts."
    assert result.ocr_text == "Alert 17: pressure low"
    assert result.trace["caption.result"] == "done"
    assert result.trace["ocr.result"] == "done"
    assert result.trace["config"] == {
        "default.caption_enabled": True,
        "default.ocr_enabled": True,
        "default.caption.thinking_enabled": True,
        "default.ocr.thinking_enabled": False,
    }
    assert "Mention the most important alert." in model.calls[0][1]
    assert "OCR assistant" in model.calls[1][1]
    assert "Mention the most important alert." not in model.calls[1][1]
    assert model.calls[0][2].thinking is True
    assert model.calls[1][2].thinking is False
    assert [call[4] for call in model.calls] == [("image_caption", ""), ("image_ocr", "")]


def test_default_pipeline_records_caption_failure_and_still_runs_ocr():
    model = FakeVLM(RuntimeError("caption endpoint unavailable"), "Visible text")

    result = run_default_image_pipeline(model, b"original")

    assert result.caption == ""
    assert result.ocr_text == "Visible text"
    assert result.trace["caption.result"] == "failed"
    assert result.trace["caption.error"] == "caption endpoint unavailable"
    assert result.trace["ocr.result"] == "done"
    assert result.vlm_error.args == ("caption endpoint unavailable",)


def test_default_pipeline_records_ocr_failure_without_losing_caption():
    model = FakeVLM("A clear photo of a warning sign.", RuntimeError("OCR endpoint unavailable"))

    result = run_default_image_pipeline(model, b"original")

    assert result.caption == "A clear photo of a warning sign."
    assert result.ocr_text == ""
    assert result.trace["ocr.result"] == "failed"
    assert result.trace["ocr.error_code"] == "OCR_REQUEST_FAILED"
    assert result.vlm_error.args == ("OCR endpoint unavailable",)


def test_default_pipeline_switches_leave_explicit_skipped_trace_results():
    model = FakeVLM("unused", "unused")
    result = run_default_image_pipeline(
        model,
        b"original",
        params={"default.caption_enabled": False, "default.ocr_enabled": False},
    )

    assert result.trace["actions"] == ["caption", "ocr"]
    assert result.trace["caption.result"] == "skipped_disabled"
    assert result.trace["ocr.result"] == "skipped_disabled"
    assert result.caption == result.ocr_text == ""
    assert not model.calls


def test_smart_ocr_observes_then_preprocesses_and_reads_in_order():
    model = FakeVLM(
        "contain.text: block\ncontain.data_visual: false\nlayout.margin: large\n"
        "layout.upright: false\nDESCRIPTION: A photographed invoice.",
        "Invoice number: 17",
    )
    preprocessor = FakePreprocessor()
    result = run_smart_ocr_pipeline(
        model,
        b"original",
        params={
            "smartocr.preprocess.mode": "auto",
            "smartocr.observation.thinking_enabled": True,
            "smartocr.ocr.thinking_enabled": False,
        },
        description_language="en-US",
        custom_instructions="Focus on alarm codes.",
        preprocessor=preprocessor,
    )

    assert result.trace["actions"] == [
        "observation", "preprocess", "ocr"
    ]
    assert result.caption == "A photographed invoice."
    assert result.ocr_text == "Invoice number: 17"
    assert result.image_bytes == b"rectified"
    assert result.trace["ocr.result"] == "done"
    assert result.trace["preprocess.result"] == "done"
    assert result.trace["image_attrs"] == result.attrs.attributes
    assert "Focus on alarm codes." in model.calls[0][1]
    assert "layout.margin:" in model.calls[0][1]
    assert "OCR assistant" in model.calls[1][1]
    assert "Focus on alarm codes." not in model.calls[1][1]
    assert model.calls[0][2].thinking is True
    assert model.calls[1][0] == [b"rectified"]
    assert model.calls[0][4] == ("image_observation", "")
    assert model.calls[1][4] == ("image_ocr", "")
    assert preprocessor.calls[0][0] == b"original"
    assert preprocessor.calls[0][1] == 60


def test_smart_ocr_skips_reading_when_complete_attributes_vote_no():
    model = FakeVLM("contain.text: sparse\ncontain.data_visual: false\nDESCRIPTION: A logo.", "unused")
    preprocessor = FakePreprocessor()
    result = run_smart_ocr_pipeline(model, b"original", preprocessor=preprocessor)

    assert result.caption == "A logo."
    assert result.ocr_text == ""
    assert result.trace["ocr.result"] == "skipped_attr_policy"
    assert result.trace["actions"] == ["observation"]
    assert preprocessor.calls == []
    assert len(model.calls) == 1


def test_smart_ocr_falls_back_to_ocr_when_observation_fails_by_default():
    model = FakeVLM(RuntimeError("vision unavailable"), "Invoice total 25")
    result = run_smart_ocr_pipeline(model, b"original")

    assert result.trace["observation.result"] == "failed"
    assert result.trace["observation.caption_result"] == "failed"
    assert result.attrs.schema == ""
    assert result.trace["ocr.result"] == "done"
    assert result.ocr_text == "Invoice total 25"
    assert result.trace["actions"] == ["observation", "preprocess", "ocr"]
    assert result.trace["preprocess.result"] == "skipped_off"


def test_smart_ocr_can_skip_when_observation_fails_and_fallback_is_disabled():
    model = FakeVLM(RuntimeError("vision unavailable"), "unused")
    result = run_smart_ocr_pipeline(
        model, b"original", params={"smartocr.ocr_on_unobserved": False}
    )

    assert result.trace["ocr.result"] == "skipped_observation_failed"
    assert result.trace["actions"] == ["observation"]
    assert len(model.calls) == 1


def test_smart_ocr_keeps_original_image_when_preprocessing_fails():
    model = FakeVLM("contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A form.", "readable")
    preprocessor = FakePreprocessor(error=TimeoutError("timed out"))
    result = run_smart_ocr_pipeline(
        model,
        b"original",
        params={"smartocr.preprocess.mode": "always"},
        preprocessor=preprocessor,
    )

    assert result.trace["preprocess.result"] == "failed"
    assert result.trace["preprocess.error"] == "timed out"
    assert result.trace["ocr.result"] == "done"
    assert result.image_bytes == b"original"
    assert model.calls[1][0] == [b"original"]


def test_smart_ocr_records_ocr_failure_without_losing_observation_caption():
    model = FakeVLM(
        "contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A form.",
        RuntimeError("provider failed"),
    )
    result = run_smart_ocr_pipeline(model, b"original")

    assert result.caption == "A form."
    assert result.trace["ocr.result"] == "failed"
    assert result.trace["ocr.error_code"] == "OCR_REQUEST_FAILED"
    assert result.trace["actions"] == ["observation", "preprocess", "ocr"]


def test_smart_ocr_settings_schema_matches_pipeline_declaration_order():
    spec = smart_ocr_pipeline_spec()

    assert spec["id"] == "smartocr"
    assert [field["key"] for field in spec["fields"]] == [
        "preprocess.mode",
        "ocr_on_unobserved",
        "observation.thinking_enabled",
        "ocr.thinking_enabled",
        "note_flow",
    ]
    assert spec["fields"][0]["default"] == "off"
    assert spec["fields"][1]["default"] is True
    assert spec["fields"][-1]["group"] == "note"
    assert "rules" not in spec


def test_smart_ocr_marks_invalid_model_text_without_storing_it():
    model = FakeVLM(
        "contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A form.",
        "| --- | --- |\n| | |",
    )

    result = run_smart_ocr_pipeline(model, b"original")

    assert result.caption == "A form."
    assert result.ocr_text == ""
    assert result.trace["ocr.result"] == "failed"
    assert result.trace["ocr.error_code"] == "OCR_INVALID_OUTPUT"
    assert result.trace["ocr.rejection_reason"] == "no_readable_content"


def test_smart_ocr_uses_scanned_pdf_prompt_and_records_no_text():
    model = FakeVLM(
        "contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A scanned page.",
        "No text content.",
    )
    result = run_smart_ocr_pipeline(
        model, b"original", image_source_type="scanned_pdf"
    )

    assert result.trace["ocr.result"] == "skipped_no_text"
    assert result.trace["ocr.prompt"] == "scanned_pdf"
    assert "Ignore headers, footers, and page numbers" in model.calls[1][1]


def test_smart_ocr_preprocess_decline_keeps_original_image_for_ocr():
    model = FakeVLM(
        "contain.text: block\ncontain.data_visual: false\nlayout.margin: large\n"
        "layout.upright: false\nDESCRIPTION: A scan.",
        "readable text",
    )
    preprocessor = FakePreprocessor(result=(b"", True))
    result = run_smart_ocr_pipeline(
        model,
        b"original",
        params={"smartocr.preprocess.mode": "auto"},
        preprocessor=preprocessor,
    )

    assert result.trace["preprocess.result"] == "skipped_declined"
    assert result.image_bytes == b"original"
    assert model.calls[1][0] == [b"original"]
