from io import BytesIO

from PIL import Image
import pytest

from rag_agentic.models.embedding_contracts import ImageInputLimits
from rag_agentic.models.imageprep import prepare_embedding_image


def _png(mode="RGB", size=(16, 16)):
    image = Image.new(mode, size, (20, 40, 60) if mode in {"RGB", "RGBA"} else 128)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_keeps_accepted_color_image_bytes_unchanged():
    source = _png()

    prepared = prepare_embedding_image(source, ImageInputLimits(max_bytes=100_000, mime_types=("image/png",)))

    assert prepared.data == source
    assert prepared.mime_type == "image/png"


def test_keeps_accepted_color_jpeg_bytes_unchanged():
    output = BytesIO()
    Image.effect_noise((16, 16), 40).convert("RGB").save(output, format="JPEG")
    source = output.getvalue()

    prepared = prepare_embedding_image(source, ImageInputLimits())

    assert prepared.data == source
    assert prepared.mime_type == "image/jpeg"


def test_converts_disallowed_image_to_an_accepted_format():
    output = BytesIO()
    Image.new("RGB", (8, 8), "red").save(output, format="GIF")

    prepared = prepare_embedding_image(output.getvalue(), ImageInputLimits(mime_types=("image/png",)))

    assert prepared.mime_type == "image/png"
    with Image.open(BytesIO(prepared.data)) as decoded:
        assert decoded.format == "PNG"
        assert decoded.mode in {"RGB", "RGBA"}


def test_prefers_jpeg_when_reencoding_and_both_formats_are_accepted():
    output = BytesIO()
    Image.new("RGB", (8, 8), "red").save(output, format="GIF")

    prepared = prepare_embedding_image(
        output.getvalue(), ImageInputLimits(mime_types=("image/png", "image/jpeg"))
    )

    assert prepared.mime_type == "image/jpeg"
    with Image.open(BytesIO(prepared.data)) as decoded:
        assert decoded.format == "JPEG"


def test_reencodes_grayscale_png_to_color_channels_losslessly():
    source = _png("L")

    prepared = prepare_embedding_image(source, ImageInputLimits())

    assert prepared.mime_type == "image/png"
    with Image.open(BytesIO(prepared.data)) as decoded:
        assert decoded.mode == "RGBA"
        assert decoded.getpixel((0, 0))[:3] == (128, 128, 128)


def test_scales_image_until_it_fits_byte_limit():
    noisy = Image.effect_noise((512, 512), 100).convert("RGB")
    output = BytesIO()
    noisy.save(output, format="PNG")
    source = output.getvalue()

    prepared = prepare_embedding_image(source, ImageInputLimits(max_bytes=8_000))

    assert len(prepared.data) <= 8_000
    with Image.open(BytesIO(prepared.data)) as decoded:
        assert decoded.format == "JPEG"
        assert decoded.width < 512
        assert decoded.width == decoded.height


def test_flattens_transparency_on_white_for_jpeg_only_endpoints():
    source_image = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    output = BytesIO()
    source_image.save(output, format="PNG")

    prepared = prepare_embedding_image(
        output.getvalue(), ImageInputLimits(mime_types=("image/jpeg",))
    )

    assert prepared.mime_type == "image/jpeg"
    with Image.open(BytesIO(prepared.data)) as decoded:
        red, green, blue = decoded.convert("RGB").getpixel((4, 4))
        assert min(red, green, blue) > 240


def test_reports_invalid_or_unrepresentable_images():
    with pytest.raises(ValueError, match="image is empty"):
        prepare_embedding_image(b"", ImageInputLimits())
    with pytest.raises(ValueError, match="not an image"):
        prepare_embedding_image(b"<svg xmlns='http://www.w3.org/2000/svg'/>", ImageInputLimits())
    with pytest.raises(ValueError, match="takes none of the formats"):
        prepare_embedding_image(_png(), ImageInputLimits(mime_types=("image/webp",)))
    with pytest.raises(ValueError, match="does not fit 100 bytes even scaled down"):
        prepare_embedding_image(
            _png(size=(64, 64)), ImageInputLimits(max_bytes=100)
        )
