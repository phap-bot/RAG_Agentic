import io
import threading

import pytest

from rag_agentic.models.sse import SSEReader


def read_all(body):
    reader = SSEReader(io.BytesIO(body.encode("utf-8")))
    events = []
    while True:
        try:
            event = reader.read_event()
        except EOFError:
            return events
        events.append("[DONE]" if event.done else event.data.decode("utf-8"))


@pytest.mark.parametrize("body", ["data: [DONE]\n", "data:[DONE]\n", "data: [DONE] \n", "data: [DONE]\r\n"])
def test_done_sentinel_variants(body):
    assert read_all(body) == ["[DONE]"]


def test_skips_non_data_lines_joins_multiline_payload_and_keeps_done_exact():
    body = ": keep-alive\nevent: content_block_delta\nid: 42\ndata: {\"a\":\n"
    body += "data: 1}\n\ndata: {\"text\":\"[DONE]\"}\ndata: [DONE]\n"
    assert read_all(body) == ['{"a":\n1}', '{"text":"[DONE]"}', "[DONE]"]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_provider_json_framing_accepts_bom_and_newline_styles(newline, bom):
    body = (
        bom + ": heartbeat" + newline + "event: message" + newline
        + 'data: {"choices":' + newline
        + 'data: [{"delta":{"content":"hello"},"finish_reason":"stop"}] }'
        + newline + newline + "data: [DONE]" + newline
    )
    events = read_all(body)
    assert len(events) == 2
    assert '"hello"' in events[0]
    assert events[1] == "[DONE]"


def test_adjacent_packets_and_malformed_packet_boundary_are_preserved():
    assert read_all('data: {"a":1}\ndata: {"b":2}\ndata: [DONE]\n') == [
        '{"a":1}', '{"b":2}', "[DONE]"
    ]
    assert read_all('data: not-json\ndata: {"a":1}\n\n') == ["not-json", '{"a":1}']
    assert read_all('data: {\ndata: {"a":1}\n\n') == ["{", '{"a":1}']


def test_valid_json_array_can_span_data_lines_without_splitting_elements():
    assert read_all("data: [\ndata: {\"a\":1}\ndata: ]\n\n") == ['[\n{"a":1}\n]']
    assert read_all('data: {"value": tru\ndata: e}\n\n') == ['{"value": tru\ne}']


def test_single_byte_reader_handles_split_crlf_and_bom():
    class OneByteReader:
        def __init__(self, data):
            self.data = io.BytesIO(data)

        def read(self, size=-1):
            return self.data.read(1 if size != 0 else 0)

    body = '\ufeffdata: {"a":\r\ndata: 1}\r\n\r\n'.encode("utf-8")
    event = SSEReader(OneByteReader(body)).read_event()
    assert event.data == b'{"a":\n1}'


def test_complete_packet_returns_on_cr_before_open_stream_continues():
    class PausingReader:
        def __init__(self):
            self.data = b'data: {"a":1}\r'
            self.available = threading.Event()
            self.available.set()
            self.keep_open = True

        def read(self, size=1):
            if self.data:
                chunk, self.data = self.data[:size], self.data[size:]
                return chunk
            if self.keep_open:
                self.available.wait(0.02)
                return b""
            return b""

    source = PausingReader()
    reader = SSEReader(source)
    event = reader.read_event()
    assert event.data == b'{"a":1}'


def test_event_and_fragmentation_limits():
    oversized = "data: [\n" + "data: " + "0," * 65536 + "\n" + ("data: " + "0," * 65536 + "\n") * 8
    with pytest.raises(ValueError, match="SSE event exceeds"):
        SSEReader(io.BytesIO(oversized.encode())).read_event()

    too_many = "data: [\n" + "data: \n" * 128 + "data: 1]\n"
    with pytest.raises(ValueError, match="128 data lines"):
        SSEReader(io.BytesIO(too_many.encode())).read_event()

    bounded = "data: [\n" + "data: \n" * 126 + "data: 1]\n"
    event = SSEReader(io.BytesIO(bounded.encode())).read_event()
    assert event.data.endswith(b"1]")


def test_final_incomplete_payload_is_returned_at_eof():
    event = SSEReader(io.BytesIO(b"data: {\n")).read_event()
    assert event.data == b"{"

