import base64
import logging
from urllib.parse import quote

from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser

logger = logging.getLogger(__name__)


def detect_image_mime(data: bytes) -> str:
    """Detect the content type used by Go's ``http.DetectContentType``.

    Simple-format images only need the common image signatures below. The
    UTF-8 text fallback matches net/http's behavior for mislabeled textual
    payloads; unknown binary data remains ``application/octet-stream``.
    """

    sample = data[:512]
    if sample.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if sample.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if sample.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if sample.startswith(b"BM"):
        return "image/bmp"
    if sample.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    if len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"WEBP":
        return "image/webp"
    if not sample:
        return "application/octet-stream"

    try:
        text = sample.decode("utf-8")
    except UnicodeDecodeError:
        return "application/octet-stream"
    if all(char in "\t\n\r\f" or ord(char) >= 0x20 for char in text):
        return "text/plain; charset=utf-8"
    return "application/octet-stream"


class ImageParser(BaseParser):
    """Parser for standalone image files.

    Returns the image as a markdown reference with the raw image data
    in Document.images so that the Go-side ImageResolver (or main.py's
    _resolve_images) can handle storage upload.
    """

    def parse_into_text(self, content: bytes) -> Document:
        file_name = self.file_name or "image.png"
        logger.info(
            "Parsing image file=%s, size=%d bytes", file_name, len(content)
        )

        ref_path = f"images/{quote(file_name, safe='')}"
        alt = (
            file_name.replace("\r\n", " ")
            .replace("\r", " ")
            .replace("\n", " ")
            .replace("\\", "\\\\")
            .replace("[", "\\[")
            .replace("]", "\\]")
        )
        text = f"![{alt}]({ref_path})"
        images = {ref_path: base64.b64encode(content).decode()}

        return Document(content=text, images=images)
