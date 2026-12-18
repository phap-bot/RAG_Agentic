from PIL import Image

from rag_agentic.application.simple_media_parser import audio_to_result, image_to_result


def _png() -> bytes:
    from io import BytesIO

    stream = BytesIO()
    Image.new("RGB", (96, 80), "blue").save(stream, format="PNG")
    return stream.getvalue()


def test_image_to_result_preserves_original_bytes_and_escapes_markdown_path():
    data = _png()
    result = image_to_result("a[b]\\c).png", data)

    assert result.markdown_content == r"![a\[b\]\\c).png](images/a%5Bb%5D%5Cc%29.png)"
    assert len(result.image_refs) == 1
    image = result.image_refs[0]
    assert image.filename == "a[b]\\c).png"
    assert image.original_ref == "images/a%5Bb%5D%5Cc%29.png"
    assert image.mime_type == "image/png"
    assert image.image_data == data
    assert image.is_original is True


def test_image_to_result_uses_go_default_filename():
    result = image_to_result("", b"image")

    assert result.markdown_content == "![image.png](images/image.png)"
    assert result.image_refs[0].filename == "image.png"


def test_image_to_result_detects_tiff_magic():
    result = image_to_result("scan.tiff", b"II*\x00" + b"\x00" * 16)

    assert result.image_refs[0].mime_type == "image/tiff"


def test_audio_to_result_preserves_raw_data_for_asr():
    data = b"audio bytes"
    result = audio_to_result("recording.wav", data)

    assert result.markdown_content == "[Audio file: recording.wav]"
    assert result.is_audio is True
    assert result.audio_data == data


def test_audio_to_result_uses_go_default_filename():
    result = audio_to_result("", b"audio")

    assert result.markdown_content == "[Audio file: audio.mp3]"
