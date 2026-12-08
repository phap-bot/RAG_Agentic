"""Plain-text reader matching the Go simple-format reader."""

import logging

from docreader.models.document import Document
from docreader.parser.base_parser import BaseParser
from docreader.utils.endecode import decode_simple_text

logger = logging.getLogger(__name__)

TEXT_FORMATS = ("txt", "text")


class TextParser(BaseParser):
    """Return plain-text bytes as document content without transformation."""

    def parse_into_text(self, content: bytes) -> Document:
        logger.info(
            "Parsing plain-text file=%s, size=%d bytes", self.file_name, len(content)
        )
        return Document(content=decode_simple_text(content))
