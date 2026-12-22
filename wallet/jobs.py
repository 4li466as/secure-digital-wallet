"""Tiny in-process job registry so the UI can poll scan progress."""
from __future__ import annotations

import threading
import traceback
from typing import Any, Callable

_LOCK = threading.Lock()
JOBS: dict[str, dict[str, Any]] = {}


def create(job_id: str, label: str = "scan") -> None:
    with _LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "label": label,
            "state": "running",
            "stage": "queued",
            "progress": 0,
            "message": "Queued",
            "error": "",
            "detail": {},
        }


def update(job_id: str, *, stage: str | None = None, progress: int | None = None,
           message: str | None = None, detail: dict | None = None) -> None:
    with _LOCK:
        job = JOBS.get(job_id)
        if job is None:
            return
        if stage is not None:
            job["stage"] = stage
        if progress is not None:
            job["progress"] = max(0, min(100, int(progress)))
        if message is not None:
            job["message"] = message
        if detail:
            job["detail"].update(detail)


def finish(job_id: str, message: str = "Completed") -> None:
    with _LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(state="done", progress=100, stage="done", message=message)


def fail(job_id: str, error: str) -> None:
    with _LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(state="error", stage="error", message="Failed", error=error)


def get(job_id: str) -> dict[str, Any] | None:
    with _LOCK:
        job = JOBS.get(job_id)
        return dict(job) if job else None


def run_async(job_id: str, fn: Callable[[], None]) -> None:
    def target() -> None:
        try:
            fn()
        except Exception as exc:  # surface the full traceback in the log
            traceback.print_exc()
            fail(job_id, f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=target, name=f"job-{job_id}", daemon=True)
    thread.start()
