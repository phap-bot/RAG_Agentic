"""Prepare stored images for embedding and reranking model input contracts.

Ported from ``internal/models/imageprep/prepare.go``. Images are passed through
when their MIME, size, and color channels already meet the provider contract;
otherwise they are normalized and, when needed, scaled down.
"""

from __future__ import annotations

from io import BytesIO

from PIL import Image

from rag_agentic.models.embedding_contracts import EmbeddingImage, ImageInputLimits


_JPEG_QUALITY = 85
_SCALE_STEP = 0.75
_MIN_SIDE = 64


def prepare_embedding_image(data: bytes, limits: ImageInputLimits) -> EmbeddingImage:
    """Return an accepted color image or raise a provider-readable error."""
    if not data:
        raise ValueError("image is empty")
    mime_type = _detect_mime(data)
    if not mime_type.startswith("image/"):
        raise ValueError(f"not an image ({mime_type})")

    fits = _accepts(limits, mime_type) and _fits_bytes(limits, len(data))
    source = _open_image(data)
    if fits and (source is None or source.mode in {"RGB", "RGBA", "YCbCr"}):
        return EmbeddingImage(data, mime_type)
    if source is None:
        raise ValueError(f"decode {mime_type}: unsupported or corrupt image")

    # A PNG can be converted to RGB channels without losing its lossless format.
    if fits and mime_type == "image/png":
        converted = _color_image(source, png=True)
        encoded = _encode(converted, "image/png")
        if _fits_bytes(limits, len(encoded)):
            return EmbeddingImage(encoded, "image/png")

    target = "image/jpeg"
    if not _accepts(limits, target):
        target = "image/png"
        if not _accepts(limits, target):
            raise ValueError(
                "the model takes none of the formats this can produce: "
                f"{list(limits.mime_types)}"
            )

    working = source
    while True:
        encoded = _encode(_color_image(working, png=target == "image/png"), target)
        if _fits_bytes(limits, len(encoded)):
            return EmbeddingImage(encoded, target)
        width = int(working.width * _SCALE_STEP)
        height = int(working.height * _SCALE_STEP)
        if width < _MIN_SIDE or height < _MIN_SIDE:
            raise ValueError(
                f"image does not fit {limits.max_bytes} bytes even scaled down"
            )
        working = working.resize((width, height), Image.Resampling.BILINEAR)


def _detect_mime(data: bytes) -> str:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data.startswith(b"BM"):
        return "image/bmp"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if data.startswith(b"\x00\x00\x01\x00"):
        return "image/x-icon"
    return "application/octet-stream"


def _open_image(data: bytes) -> Image.Image | None:
    try:
        with Image.open(BytesIO(data)) as opened:
            opened.load()
            return opened.copy()
    except Exception:
        return None


def _accepts(limits: ImageInputLimits, mime_type: str) -> bool:
    return not limits.mime_types or mime_type in limits.mime_types


def _fits_bytes(limits: ImageInputLimits, size: int) -> bool:
    return limits.max_bytes <= 0 or size <= limits.max_bytes


def _color_image(source: Image.Image, *, png: bool) -> Image.Image:
    has_alpha = "A" in source.getbands() or "transparency" in source.info
    if png or has_alpha:
        return source.convert("RGBA")
    return source.convert("RGB")


def _encode(image: Image.Image, mime_type: str) -> bytes:
    output = BytesIO()
    if mime_type == "image/jpeg":
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
        image.save(output, format="JPEG", quality=_JPEG_QUALITY)
    else:
        image.save(output, format="PNG")
    return output.getvalue()
