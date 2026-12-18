import io

from rag_agentic.models.protocols.ollama_service import OllamaService


class Response:
    def __init__(self, payload):
        self._stream = io.BytesIO(payload)
        self.closed = False

    def __iter__(self):
        return self._stream

    def close(self):
        self.closed = True


class Connection:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_pull_model_delivers_decoded_progress_and_ignores_non_object_rows(monkeypatch):
    service = OllamaService("http://ollama.test")
    monkeypatch.setattr(service, "start_service", lambda **_kwargs: None)
    service._available = True
    monkeypatch.setattr(service, "is_model_available", lambda *_args, **_kwargs: False)
    response = Response(
        b'{"status":"pulling manifest"}\n'
        b'{"status":"downloading","total":100,"completed":40}\n'
        b'[]\n'
    )
    connection = Connection()
    monkeypatch.setattr(service, "_open", lambda *_args, **_kwargs: (connection, response))
    progress = []

    service.pull_model("local-model", progress_callback=progress.append)

    assert progress == [
        {"status": "pulling manifest"},
        {"status": "downloading", "total": 100, "completed": 40},
    ]
    assert response.closed is True
    assert connection.closed is True


def test_pull_model_does_not_call_progress_callback_after_vendor_error(monkeypatch):
    service = OllamaService("http://ollama.test")
    monkeypatch.setattr(service, "start_service", lambda **_kwargs: None)
    service._available = True
    monkeypatch.setattr(service, "is_model_available", lambda *_args, **_kwargs: False)
    response = Response(b'{"error":"registry unavailable"}\n')
    monkeypatch.setattr(service, "_open", lambda *_args, **_kwargs: (Connection(), response))
    progress = []

    try:
        service.pull_model("local-model", progress_callback=progress.append)
    except RuntimeError as exc:
        assert str(exc) == "failed to pull model: registry unavailable"
    else:
        raise AssertionError("expected Ollama pull error")
    assert progress == []
