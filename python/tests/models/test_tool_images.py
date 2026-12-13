from threading import Barrier, Event
from time import sleep

import pytest

from rag_agentic.models.agent import ToolResult
from rag_agentic.models.tool_images import (
    TOOL_IMAGE_FULL_PROMPT,
    decode_data_uri_bytes,
    describe_tool_result_images,
    tool_image_prompt,
)


def test_decode_tool_image_data_uri_accepts_unpadded_base64():
    assert decode_data_uri_bytes("data:image/png;base64,YQ==") == b"a"
    assert decode_data_uri_bytes("data:image/png;base64,YQ") == b"a"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("https://example.com/image.png", "not a data URI"),
        ("data:image/png,YQ==", "expected base64"),
        ("data:image/png;base64,%%%", "invalid base64"),
    ],
)
def test_decode_tool_image_data_uri_rejects_unsupported_inputs(value, message):
    with pytest.raises(ValueError, match=message):
        decode_data_uri_bytes(value)


def test_tool_image_prompt_uses_full_read_and_bounds_focus():
    result = ToolResult(image_detail="full", image_focus="Q1 " + "revenue " * 50)

    prompt = tool_image_prompt(result)

    assert prompt.startswith(TOOL_IMAGE_FULL_PROMPT)
    assert "The assistant is looking for: " in prompt
    assert len(prompt.split("The assistant is looking for: ", maxsplit=1)[1].splitlines()[0]) == 300


def test_tool_image_descriptions_run_concurrently_and_preserve_image_order():
    result = ToolResult(
        images=["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="]
    )
    event = Event()
    barrier = Barrier(2)
    prompts = []

    def describe(image_bytes, prompt, *, cancellation_event=None):
        assert cancellation_event is event
        prompts.append(prompt)
        barrier.wait(timeout=1)
        if image_bytes == b"a":
            sleep(0.03)
            return " description A "
        return "description B"

    descriptions = describe_tool_result_images(result, describe, cancellation_event=event)

    assert descriptions == ["description A", "description B"]
    assert len(prompts) == 2


def test_vlm_failures_leave_empty_aligned_descriptions_and_cancellation_skips_work():
    result = ToolResult(
        images=["data:image/png;base64,YQ==", "data:image/png;base64,Yg=="]
    )
    calls = []

    def describe(image_bytes, prompt, *, cancellation_event=None):
        calls.append(image_bytes)
        if image_bytes == b"a":
            raise RuntimeError("VLM unavailable")
        return "second image"

    assert describe_tool_result_images(result, describe) == ["", "second image"]
    stopped = Event()
    stopped.set()
    assert describe_tool_result_images(result, describe, cancellation_event=stopped) == ["", ""]
    assert calls == [b"a", b"b"]
