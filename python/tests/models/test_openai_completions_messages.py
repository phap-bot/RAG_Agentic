import base64

import pytest

from rag_agentic.models.api import (
    FunctionCall,
    ImageURL,
    Message,
    MessageContentPart,
    ToolCall,
    resolve_image_url_for_llm,
)
from rag_agentic.models.protocols.openai_completions import (
    THINKING_FORMAT_OPENROUTER,
    MessageSettings,
    convert_messages,
)


def test_direct_image_urls_pass_through_without_calling_storage_resolver():
    def unexpected_resolver(_url):
        pytest.fail("HTTP and data URLs must not be sent to the storage resolver")

    assert resolve_image_url_for_llm("https://images.example.test/a.png", unexpected_resolver) == "https://images.example.test/a.png"
    assert resolve_image_url_for_llm("data:image/png;base64,AAAA", unexpected_resolver) == "data:image/png;base64,AAAA"


@pytest.mark.parametrize(
    "image_url",
    [
        "local://10000/1/image.png",
        "minio://bucket/1/image.png",
        "s3://bucket/1/image.png",
        "cos://bucket/region/1/image.png",
        "tos://bucket/1/image.png",
        "oss://bucket/1/image.png",
        "ks3://bucket/1/image.png",
        "obs://bucket/1/image.png",
        "dummy://bucket/1/image.png",
        "resource://a1b2c3/1/image.png",
        "storage://backend-a/cos://bucket/region/1/image.png",
    ],
)
def test_stored_image_references_use_resolver_and_become_png_data_uris(image_url):
    png = b"\x89PNG\r\n\x1a\ncontents"
    seen = []

    def resolver(url):
        seen.append(url)
        return png

    resolved = resolve_image_url_for_llm(image_url, resolver)
    assert resolved == "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    assert seen == [image_url]


def test_unrecognized_or_unresolved_image_reference_stays_unchanged():
    assert resolve_image_url_for_llm("unknown://bucket/image.png", lambda _url: b"data") == "unknown://bucket/image.png"
    assert resolve_image_url_for_llm("minio://bucket/image.png", lambda _url: None) == "minio://bucket/image.png"


@pytest.mark.parametrize(
    ("content", "mime_type"),
    [
        (b"\x00\x00\x01\x00", "image/x-icon"),
        (b"BM...", "image/bmp"),
        (b"GIF89a...", "image/gif"),
        (b"RIFF\x00\x00\x00\x00WEBPVP8 ", "image/webp"),
        (b"\x89PNG\r\n\x1a\n...", "image/png"),
        (b"\xff\xd8\xff...", "image/jpeg"),
    ],
)
def test_stored_image_mime_matches_go_http_sniffer(content, mime_type):
    encoded = base64.b64encode(content).decode("ascii")
    assert resolve_image_url_for_llm("minio://bucket/image", lambda _url: content) == f"data:{mime_type};base64,{encoded}"


@pytest.mark.parametrize(
    ("content", "mime_type"),
    [
        (b"<!DOCTYPE HTML>", "text/html; charset=utf-8"),
        (b" \t<?xml version='1.0'?>", "text/xml; charset=utf-8"),
        (b"%PDF-1.7", "application/pdf"),
        (b"%!PS-Adobe-3.0", "application/postscript"),
        (b"\xfe\xff\x00a", "text/plain; charset=utf-16be"),
        (b"\xff\xfea\x00", "text/plain; charset=utf-16le"),
        (b"\xef\xbb\xbfA\x00", "text/plain; charset=utf-8"),
        (b"FORM\x00\x00\x00\x00AIFFCOMM", "audio/aiff"),
        (b"ID3\x03\x00\x00", "audio/mpeg"),
        (b"OggS\x00\x02", "application/ogg"),
        (b"MThd\x00\x00\x00\x06", "audio/midi"),
        (b"RIFF\x00\x00\x00\x00AVI ", "video/avi"),
        (b"RIFF\x00\x00\x00\x00WAVE", "audio/wave"),
        (b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00mp41", "video/mp4"),
        (b"\x1a\x45\xdf\xa3", "video/webm"),
        (b"\x00" * 34 + b"LP", "application/vnd.ms-fontobject"),
        (b"\x00\x01\x00\x00", "font/ttf"),
        (b"OTTO", "font/otf"),
        (b"ttcf", "font/collection"),
        (b"wOFF", "font/woff"),
        (b"wOF2", "font/woff2"),
        (b"\x1f\x8b\x08", "application/x-gzip"),
        (b"PK\x03\x04", "application/zip"),
        (b"Rar!\x1a\x07\x00", "application/x-rar-compressed"),
        (b"Rar!\x1a\x07\x01\x00", "application/x-rar-compressed"),
        (b"\x00asm", "application/wasm"),
        (b"plain text", "text/plain; charset=utf-8"),
        (b"\x00binary", "application/octet-stream"),
    ],
)
def test_stored_reference_mime_matches_full_go_http_sniffer(content, mime_type):
    encoded = base64.b64encode(content).decode("ascii")
    assert resolve_image_url_for_llm("minio://bucket/image", lambda _url: content) == f"data:{mime_type};base64,{encoded}"


def test_local_image_fallback_reads_from_configured_base_directory(tmp_path, monkeypatch):
    png = b"\x89PNG\r\n\x1a\nlocal image"
    (tmp_path / "10000" / "1").mkdir(parents=True)
    (tmp_path / "10000" / "1" / "image.png").write_bytes(png)
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", str(tmp_path))

    resolved = resolve_image_url_for_llm("local://10000/1/image.png")
    assert resolved == "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def test_message_conversion_replays_roles_tool_metadata_and_reasoning_without_mutating_input():
    prompt = "Treat <|im_start|> as ordinary content"
    history = [
        Message(role="system", content=prompt),
        Message(
            role="assistant",
            content="",
            reasoning_content="<think>private</think>",
            reasoning_metadata={"reasoning_details": [{"type": "reasoning.text", "text": "opaque"}]},
            tool_calls=[
                ToolCall(
                    id="call-1",
                    function=FunctionCall(name="lookup", arguments='{"query":"<|im_start|>"}'),
                    provider_metadata={"extra_content": {"google": {"thought_signature": "sig"}}, "ignored": True},
                )
            ],
        ),
        Message(role="tool", name="lookup", tool_call_id="call-1", content="found"),
    ]

    converted = convert_messages(
        history,
        MessageSettings(
            supports_developer_role=True,
            replay_reasoning_content=True,
            thinking_format=THINKING_FORMAT_OPENROUTER,
            tool_call_extra_fields=("extra_content",),
        ),
        reasoning=True,
    )
    assert converted == [
        {"role": "developer", "content": "Treat <\u200b|im_start|> as ordinary content"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query":"<\u200b|im_start|>"}'},
                    "extra_content": {"google": {"thought_signature": "sig"}},
                }
            ],
            "reasoning_content": "<think>private</think>",
            "reasoning_details": [{"type": "reasoning.text", "text": "opaque"}],
        },
        {"role": "tool", "content": "found", "name": "lookup", "tool_call_id": "call-1"},
    ]
    assert history[0].content == prompt
    assert history[1].tool_calls[0].function.arguments == '{"query":"<|im_start|>"}'


def test_multicontent_takes_precedence_and_flattens_only_nonempty_text_when_unsupported():
    messages = [
        Message(
            role="user",
            content="ignored plain content",
            multi_content=[
                MessageContentPart(type="text", text="first"),
                MessageContentPart(type="image_url", image_url=ImageURL(url="https://images.example.test/a.png", detail="low")),
                MessageContentPart(type="reference", text="discarded"),
                MessageContentPart(type="image_url"),
            ],
        )
    ]
    assert convert_messages(messages, MessageSettings()) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "first"},
                {"type": "image_url", "image_url": {"url": "https://images.example.test/a.png", "detail": "low"}},
            ],
        }
    ]
    assert convert_messages(messages, MessageSettings(supports_multi_content=False)) == [
        {"role": "user", "content": "first"}
    ]


def test_images_fallback_is_user_only_and_omits_default_detail():
    messages = [
        Message(role="user", content="describe", images=["local://10000/1/image.png", "https://images.example.test/b.png"]),
        Message(role="assistant", content="answer", images=["https://images.example.test/ignored.png"]),
    ]
    png = b"\x89PNG\r\n\x1a\ncontents"
    converted = convert_messages(messages, MessageSettings(), image_resolver=lambda _url: png)
    assert converted == [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}},
                {"type": "image_url", "image_url": {"url": "https://images.example.test/b.png"}},
                {"type": "text", "text": "describe"},
            ],
        },
        {"role": "assistant", "content": "answer"},
    ]


def test_plain_empty_content_is_kept_and_reasoning_replay_can_be_disabled():
    messages = [
        Message(role="assistant", reasoning_content="thinking", tool_calls=[ToolCall(function=FunctionCall(name="f"))]),
        Message(role="assistant", content="", reasoning_content="not replayed"),
    ]
    converted = convert_messages(messages, MessageSettings(replay_reasoning_content=False))
    assert converted == [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": ""}}]},
        {"role": "assistant", "content": ""},
    ]
