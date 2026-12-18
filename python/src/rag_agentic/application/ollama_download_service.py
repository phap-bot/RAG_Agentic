"""Application service for Ollama inventory and background model downloads.

Ports the Ollama management workflow from Go's InitializationHandler. Task
state is process-local, matching the source implementation's in-memory map.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import os
from threading import Lock, Thread
from typing import Any, Mapping
from uuid import uuid4

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class DownloadTask:
    id: str
    model_name: str
    status: str
    progress: float
    message: str
    start_time: datetime
    end_time: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["modelName"] = result.pop("model_name")
        result["startTime"] = _timestamp(self.start_time)
        result.pop("start_time")
        if self.end_time is None:
            result.pop("end_time")
        else:
            result["endTime"] = _timestamp(self.end_time)
            result.pop("end_time")
        return result


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class DownloadTaskNotFoundError(LookupError):
    """Raised when a requested download task is not in this process."""


class OllamaDownloadService:
    def __init__(self, ollama_service: Any, *, base_url: str | None = None):
        self._ollama = ollama_service
        self._base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL") or "http://host.docker.internal:11434"
        )
        self._lock = Lock()
        self._tasks: dict[str, DownloadTask] = {}

    def check_status(self) -> dict[str, Any]:
        try:
            self._ollama.start_service()
        except Exception as exc:
            logger.info("Ollama service unavailable: %s", exc)
            return {"success": True, "data": {"available": False, "error": str(exc), "baseUrl": self._base_url}}
        try:
            version = self._ollama.get_version()
        except Exception:
            logger.exception("failed to read Ollama version")
            version = "unknown"
        return {"success": True, "data": {"available": self._ollama.is_available, "version": version, "baseUrl": self._base_url}}

    def check_models(self, model_names: list[str]) -> dict[str, Any]:
        if not self._ollama.is_available:
            self._ollama.start_service()
        statuses: dict[str, bool] = {}
        for name in model_names:
            try:
                statuses[name] = bool(self._ollama.is_model_available(name))
            except Exception:
                logger.exception("failed to check Ollama model availability model=%s", name)
                statuses[name] = False
        return {"success": True, "data": {"models": statuses}}

    def list_models(self) -> dict[str, Any]:
        if not self._ollama.is_available:
            self._ollama.start_service()
        models = self._ollama.list_models_detailed()
        return {"success": True, "data": {"models": [asdict(model) for model in models]}}

    def start_download(self, model_name: str) -> dict[str, Any]:
        if not self._ollama.is_available:
            self._ollama.start_service()
        if self._ollama.is_model_available(model_name):
            return {"success": True, "message": "模型已存在", "data": {"modelName": model_name, "status": "completed", "progress": 100.0}}
        with self._lock:
            for task in self._tasks.values():
                if task.model_name == model_name and task.status in {"pending", "downloading"}:
                    return {"success": True, "message": "模型下载任务已存在", "data": self._download_response(task)}
            task = DownloadTask(str(uuid4()), model_name, "pending", 0.0, "准备下载", datetime.now(timezone.utc))
            self._tasks[task.id] = task
        Thread(target=self._download_model, args=(task.id,), name=f"ollama-download-{task.id}", daemon=True).start()
        logger.info("created Ollama download task id=%s model=%s", task.id, model_name)
        return {"success": True, "message": "模型下载任务已创建", "data": self._download_response(task)}

    def get_progress(self, task_id: str) -> dict[str, Any]:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise DownloadTaskNotFoundError(task_id)
            snapshot = task.to_dict()
        return {"success": True, "data": snapshot}

    def list_tasks(self) -> dict[str, Any]:
        with self._lock:
            tasks = [task.to_dict() for task in self._tasks.values()]
        return {"success": True, "data": tasks}

    @staticmethod
    def _download_response(task: DownloadTask) -> dict[str, Any]:
        return {"taskId": task.id, "modelName": task.model_name, "status": task.status, "progress": task.progress}

    def _download_model(self, task_id: str) -> None:
        self._update(task_id, status="downloading", progress=0.0, message="开始下载模型")
        with self._lock:
            task = self._tasks.get(task_id)
            model_name = task.model_name if task else ""
        if not model_name:
            return
        try:
            self._ollama.pull_model(model_name, timeout=12 * 60 * 60, progress_callback=lambda item: self._progress(task_id, item))
        except Exception as exc:
            logger.exception("failed to download Ollama model task_id=%s", task_id)
            self._update(task_id, status="failed", progress=0.0, message=f"下载失败: {exc}", finish=True)
            return
        self._update(task_id, status="completed", progress=100.0, message="下载完成", finish=True)

    def _progress(self, task_id: str, item: Mapping[str, Any]) -> None:
        status = item.get("status")
        percent = 0.0
        message = "下载中"
        total, completed = item.get("total"), item.get("completed")
        if isinstance(total, (int, float)) and isinstance(completed, (int, float)) and total > 0 and completed > 0:
            percent = float(completed) / float(total) * 100
            message = f"下载中: {percent:.1f}% ({status or ''})"
        elif status:
            message = str(status)
        self._update(task_id, status="downloading", progress=percent, message=message)

    def _update(self, task_id: str, *, status: str, progress: float, message: str, finish: bool = False) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return
            task.status = status
            task.progress = progress
            task.message = message
            if finish:
                task.end_time = datetime.now(timezone.utc)


__all__ = ["DownloadTask", "DownloadTaskNotFoundError", "OllamaDownloadService"]
