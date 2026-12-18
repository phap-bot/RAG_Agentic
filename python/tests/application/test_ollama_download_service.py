from threading import Event

import pytest

from rag_agentic.application.ollama_download_service import (
    DownloadTaskNotFoundError,
    OllamaDownloadService,
)


class FakeOllama:
    def __init__(self):
        self.is_available = True
        self.available_models = set()
        self.pull_started = Event()
        self.pull_finished = Event()
        self.pull_error = None

    def start_service(self):
        self.is_available = True

    def get_version(self):
        return "0.5.0"

    def is_model_available(self, name):
        return name in self.available_models

    def list_models_detailed(self):
        return []

    def pull_model(self, name, *, timeout, progress_callback):
        self.pull_started.set()
        progress_callback({"status": "pulling model", "total": 200, "completed": 50})
        self.pull_finished.wait(2)
        if self.pull_error:
            raise self.pull_error
        self.available_models.add(name)


def test_download_task_reports_ollama_progress_and_completion():
    ollama = FakeOllama()
    service = OllamaDownloadService(ollama)
    response = service.start_download("llama3")
    task_id = response["data"]["taskId"]
    assert ollama.pull_started.wait(1)
    progress = service.get_progress(task_id)["data"]
    assert progress["status"] == "downloading"
    assert progress["progress"] == 25
    assert progress["message"] == "下载中: 25.0% (pulling model)"

    ollama.pull_finished.set()
    for _ in range(100):
        progress = service.get_progress(task_id)["data"]
        if progress["status"] == "completed":
            break
        Event().wait(0.01)
    assert progress["status"] == "completed"
    assert progress["progress"] == 100
    assert progress["endTime"].endswith("Z")


def test_download_reuses_pending_task_and_existing_model_short_circuits():
    ollama = FakeOllama()
    service = OllamaDownloadService(ollama)
    first = service.start_download("llama3")
    second = service.start_download("llama3")
    assert second["data"]["taskId"] == first["data"]["taskId"]
    ollama.pull_finished.set()
    assert ollama.pull_started.wait(1)

    ollama.available_models.add("mistral")
    existing = service.start_download("mistral")
    assert existing["data"] == {"modelName": "mistral", "status": "completed", "progress": 100.0}


def test_download_failure_is_retained_in_task_state():
    ollama = FakeOllama()
    ollama.pull_error = RuntimeError("registry unavailable")
    ollama.pull_finished.set()
    service = OllamaDownloadService(ollama)
    task_id = service.start_download("llama3")["data"]["taskId"]
    assert ollama.pull_started.wait(1)
    for _ in range(100):
        progress = service.get_progress(task_id)["data"]
        if progress["status"] == "failed":
            break
        Event().wait(0.01)
    assert progress["status"] == "failed"
    assert "registry unavailable" in progress["message"]


def test_task_lookup_raises_domain_error():
    with pytest.raises(DownloadTaskNotFoundError):
        OllamaDownloadService(FakeOllama()).get_progress("missing")
