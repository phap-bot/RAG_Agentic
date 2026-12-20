import codecs
from io import BytesIO
from threading import Event

import pytest

from rag_agentic.application.simple_text_parser import decode_text_content
from rag_agentic.application.text_encoding import new_reader


@pytest.mark.parametrize(
    "content",
    [
        b"",
        "plain UTF-8 文本".encode("utf-8"),
        b"\xef\xbb\xbfUTF-8 BOM",
        "姓名,城市\n张三,北京\n".encode("gbk"),
        ("legacy " * 20_000).encode("gb18030"),
        codecs.BOM_UTF16_LE + "中文🍎".encode("utf-16-le"),
        codecs.BOM_UTF16_BE + "中文🍎".encode("utf-16-be"),
        b"\x93Quoted\x94 text \x96 costs 5 \x80.",
        b"caf\xe9 \x81 menu",
        b"\xff\xfe\x00",
    ],
    ids=[
        "empty",
        "utf8",
        "utf8-bom",
        "gbk",
        "large-gb18030",
        "utf16-le",
        "utf16-be",
        "windows-1252",
        "latin1-fallback",
        "malformed-utf16",
    ],
)
def test_new_reader_matches_existing_decoder(content):
    reader, converted = new_reader(BytesIO(content))
    assert reader.read(7) + reader.read() == decode_text_content(content).encode("utf-8")
    if not converted:
        assert content.decode("utf-8").encode("utf-8") == content


def test_new_reader_validates_full_input_with_bounded_reads():
    class BoundedSource(BytesIO):
        largest_read = 0

        def read(self, size=-1):
            self.largest_read = max(self.largest_read, size)
            return super().read(min(size, 997) if size >= 0 else size)

    content = (b"x" * (128 * 1024)) + "中文🍎".encode("gb18030")
    source = BoundedSource(content)
    reader, converted = new_reader(source)
    assert converted
    assert reader.read() == decode_text_content(content).encode("utf-8")
    assert source.largest_read <= 32 * 1024


def test_new_reader_propagates_cancellation_during_validation_and_consumption():
    cancellation = Event()
    cancellation.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        new_reader(BytesIO(b"text"), cancellation)

    cancellation.clear()
    reader, _ = new_reader(BytesIO(b"legacy \x93 text"), cancellation)
    cancellation.set()
    with pytest.raises(InterruptedError, match="cancelled"):
        reader.read()

    class CancellingSource(BytesIO):
        def read(self, size=-1):
            result = super().read(size)
            if self.tell() > 2:
                cancellation.set()
            return result

    cancellation.clear()
    with pytest.raises(InterruptedError, match="cancelled"):
        new_reader(CancellingSource(b"x" * 64_000), cancellation)


def test_new_reader_propagates_source_errors():
    class BrokenSource(BytesIO):
        def read(self, size=-1):
            raise OSError("storage read failed")

    with pytest.raises(OSError, match="storage read failed"):
        new_reader(BrokenSource(b"text"))
