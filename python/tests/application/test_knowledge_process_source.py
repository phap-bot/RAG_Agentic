from __future__ import annotations

import pytest

from rag_agentic.application import knowledge_process_source as source
from rag_agentic.models.document_process import DocumentProcessPayload
from rag_agentic.models.http_transport import HTTPError


class Response:
    def __init__(self, body=b"abc", headers=None, status=200):
        self.body = body
        self.headers = headers or {}
        self.status = status
        self.closed = False

    def read(self, size=-1):
        result, self.body = self.body[:size], self.body[size:]
        return result

    def close(self):
        self.closed = True


class Client:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.response


def test_source_precedence_matches_go():
    assert source.select_document_source(DocumentProcessPayload(file_url="f", url="u", passages=["p"])) == "file_url"
    assert source.select_document_source(DocumentProcessPayload(url="u", passages=["p"])) == "url"
    assert source.select_document_source(DocumentProcessPayload(passages=[""])) == "passages"
    assert source.select_document_source(DocumentProcessPayload(passages=[])) == "file"


def test_passage_offsets_skip_empty_and_count_unicode_codepoints():
    chunks = source.build_passage_chunks(["猫😀", "", "ab"])
    assert [(chunk.content, chunk.seq, chunk.start, chunk.end) for chunk in chunks] == [
        ("猫😀", 0, 0, 2),
        ("ab", 2, 2, 4),
    ]


def test_download_resolves_filename_and_type_from_headers(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)
    response = Response(headers={"Content-Disposition": 'attachment; filename="report.PDF"'})
    client = Client(response)
    result = source.download_file_url("https://example.test/download", client=client)
    assert (result.content, result.file_name, result.file_type) == (b"abc", "report.PDF", "PDF")
    assert response.closed
    assert client.calls[0][0:2] == ("GET", "https://example.test/download")


def test_download_prefers_payload_name_and_type(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)
    result = source.download_file_url(
        "https://example.test/file.txt",
        file_name="chosen.md",
        file_type="custom",
        client=Client(Response()),
    )
    assert (result.file_name, result.file_type) == ("chosen.md", "custom")


def test_download_rejects_declared_oversize_and_closes(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)
    monkeypatch.setattr(source, "max_file_url_size_bytes", lambda: 2)
    response = Response(headers={"Content-Length": "3"})
    with pytest.raises(ValueError, match="exceeds URL import limit"):
        source.download_file_url("https://example.test/a.pdf", client=Client(response))
    assert response.closed


def test_download_requires_exact_http_200_and_closes(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)
    response = Response(status=201)
    with pytest.raises(RuntimeError, match="remote server returned status 201"):
        source.download_file_url("https://example.test/a.pdf", client=Client(response))
    assert response.closed


def test_download_normalizes_http_error_like_go(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)

    class FailingClient:
        def request(self, *_args, **_kwargs):
            raise HTTPError(404, "missing body", {})

    with pytest.raises(RuntimeError, match="remote server returned status 404"):
        source.download_file_url(
            "https://example.test/missing", client=FailingClient()
        )


def test_url_filename_uses_decoded_path_before_basename():
    assert source._filename_from_url("https://example.test/folder%2Freport.pdf") == "report.pdf"


def test_download_rejects_streamed_oversize_and_closes(monkeypatch):
    monkeypatch.setattr(source, "validate_url_for_ssrf", lambda _: None)
    monkeypatch.setattr(source, "max_file_url_size_bytes", lambda: 2)
    response = Response(body=b"abc")
    with pytest.raises(ValueError, match="exceeds URL import limit"):
        source.download_file_url("https://example.test/a.pdf", client=Client(response))
    assert response.closed


def test_download_validates_ssrf_before_network_request(monkeypatch):
    def reject(_):
        raise ValueError("blocked")

    monkeypatch.setattr(source, "validate_url_for_ssrf", reject)
    client = Client(Response())
    with pytest.raises(ValueError, match="blocked"):
        source.download_file_url("http://127.0.0.1/private", client=client)
    assert client.calls == []


def test_file_type_validation_is_case_insensitive():
    source.validate_downloaded_file_type("PDF")
    with pytest.raises(ValueError, match="unsupported file type"):
        source.validate_downloaded_file_type("exe")
