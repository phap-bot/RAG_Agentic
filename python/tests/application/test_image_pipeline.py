from rag_agentic.application.image_pipeline import (
    run_smart_ocr_pipeline,
    smart_ocr_pipeline_spec,
)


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
