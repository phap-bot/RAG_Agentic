from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json

import pytest
from PIL import Image

from rag_agentic.application.image_multimodal_handler import process_image_multimodal
from rag_agentic.application.image_task_lifecycle import SkipRetryError


PAYLOAD = {
    "tenant_id": 7,
    "knowledge_id": "knowledge-1",
    "knowledge_base_id": "kb-1",
    "chunk_id": "parent-1",
    "image_url": "local://tenant/image.png",
    "image_index": 2,
    "source_locators": [{"type": "pdf", "page": 5}],
    "image_pipeline": "smartocr",
    "image_pipeline_params": {"smartocr.preprocess.mode": "off"},
    "image_actions": {"ocr": {"on": [{"prop": "contain.text", "is": "block"}]}},
}


class Model:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def predict(self, images, prompt, options=None, *, cancellation_event=None):
        self.calls.append((images, prompt, options, cancellation_event))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class Repository:
    def __init__(self, create_error=None):
        self.chunks = {}
        self.create_error = create_error
        self.events = []

    def create_chunks(self, chunks):
        self.events.append("persist")
        if self.create_error:
            raise self.create_error
        self.chunks.update((chunk["id"], dict(chunk)) for chunk in chunks)

    def get_chunk_by_id_only(self, chunk_id):
        return self.chunks[chunk_id]

    def update_chunk(self, chunk):
        self.chunks[chunk["id"]] = dict(chunk)


class TextIndex:
    def __init__(self, repository, error=None):
        self.repository = repository
        self.error = error
        self.rows = []

    def batch_index(self, model, rows):
        assert set(self.repository.chunks) == {row["chunk_id"] for row in rows}
        self.repository.events.append("index")
        if self.error:
            raise self.error
        self.rows.extend(rows)


class ImageModel(Model):
    def accepts_images(self):
        return False

    def image_limits(self):
        raise AssertionError("image vectors are disabled for this test")


def valid_png():
    output = BytesIO()
    Image.new("RGB", (4, 4), "blue").save(output, format="PNG")
    return output.getvalue()


def test_process_runs_selected_pipeline_persists_source_located_chunks_then_indexes():
    source = valid_png()
    model = Model(
        [
            "contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A chart.",
            "Revenue 2025: 42",
        ]
    )
    repository = Repository()
    text_index = TextIndex(repository)
    output = {"vlm_model_id": "vision-1"}

    process_image_multimodal(
        PAYLOAD,
        model,
        {"model_id": "vision-1"},
        output,
        image_reader=lambda payload: source,
        repository=repository,
        needs_embedding_model=True,
        embedding_model=ImageModel([]),
        text_index=text_index,
        now=datetime(2026, 12, 1, tzinfo=timezone.utc),
        id_factory=iter(("ocr-id", "caption-id", "vector-id")).__next__,
    )

    assert output["vlm_model_id"] == "vision-1"
    assert output["actions"] == ["observation", "preprocess", "ocr"]
    assert output["image_bytes"] == len(source)
    assert output["chunks_created"] == 2
    assert output["indexed"] is True
    assert output["outcome"] == "done"
    assert repository.events == ["persist", "index"]
    assert [row["chunk_type"] for row in repository.chunks.values()] == [
        "image_ocr", "image_caption"
    ]
    assert text_index.rows[0]["source_type"] == 0
    image_info = json.loads(repository.chunks["ocr-id"]["image_info"])[0]
    assert image_info["sha256"] == sha256(source).hexdigest()
    assert image_info["attrs"]["attrs"]["source.page"] == 5
    assert image_info["attrs"]["attrs"]["source.image_index"] == 2
    assert "source.page" not in output["image_attrs"]


def test_partial_ocr_failure_keeps_caption_chunk_and_marks_partial_outcome():
    model = Model(
        [
            "contain.text: block\ncontain.data_visual: false\nDESCRIPTION: A warning sign.",
            RuntimeError("OCR service unavailable"),
        ]
    )
    repository = Repository()
    output = {}

    process_image_multimodal(
        PAYLOAD,
        model,
        {},
        output,
        image_reader=lambda _payload: valid_png(),
        repository=repository,
        needs_embedding_model=False,
        embedding_model=None,
        text_index=None,
        id_factory=lambda: "caption-id",
    )

    assert list(repository.chunks.values())[0]["chunk_type"] == "image_caption"
    assert output["ocr.result"] == "failed"
    assert output["outcome"] == "partial_failure"
    assert output["indexed"] is True


def test_invalid_input_is_permanent_and_never_calls_the_vlm():
    model = Model([])
    output = {}

    with pytest.raises(SkipRetryError, match="invalid source image"):
        process_image_multimodal(
            PAYLOAD,
            model,
            {},
            output,
            image_reader=lambda _payload: b"<html>not an image</html>",
            repository=Repository(),
            needs_embedding_model=False,
            embedding_model=None,
            text_index=None,
        )

    assert not model.calls
    assert output["input_error"]
    assert output["outcome"] == "skipped_unreadable_image"


def test_requested_extraction_failure_without_content_fails_image_for_retry_policy():
    model = Model([RuntimeError("caption request failed"), RuntimeError("OCR request failed")])
    output = {}

    with pytest.raises(RuntimeError, match="image produced no content"):
        process_image_multimodal(
            {**PAYLOAD, "image_pipeline": "default"},
            model,
            {},
            output,
            image_reader=lambda _payload: valid_png(),
            repository=Repository(),
            needs_embedding_model=False,
            embedding_model=None,
            text_index=None,
        )

    assert output["outcome"] == "failed"
    assert "caption.error" in output
    assert output["ocr.result"] == "failed"
