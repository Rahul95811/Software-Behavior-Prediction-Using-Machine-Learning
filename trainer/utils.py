"""Shared paths and helpers for the AI Model Trainer."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
REGISTRY_PATH = os.path.join(MODELS_DIR, "registry.json")
ACTIVE_PATH = os.path.join(MODELS_DIR, "active.json")
ORIGINAL_MODEL = {
    "id": "original_lstm",
    "name": "Project LSTM (Default)",
    "model_type": "LSTM",
    "dataset": "Help Desk Event Log",
    "accuracy": 79.07,
    "created_at": "project-default",
    "status": "active",
    "path": BASE_DIR,
    "is_original": True,
}

_lock = threading.Lock()
_jobs: dict[str, dict[str, Any]] = {}


def ensure_dirs() -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    if not os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
            json.dump([ORIGINAL_MODEL], f, indent=2)
    if not os.path.exists(ACTIVE_PATH):
        with open(ACTIVE_PATH, "w", encoding="utf-8") as f:
            json.dump(
                {"id": "original_lstm", "path": BASE_DIR, "model_type": "LSTM"},
                f,
                indent=2,
            )


def now_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


def get_job(job_id: str) -> dict[str, Any] | None:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def update_job(job_id: str, **kwargs) -> None:
    with _lock:
        if job_id not in _jobs:
            _jobs[job_id] = {
                "id": job_id,
                "status": "queued",
                "stage": "init",
                "progress": 0,
                "message": "",
                "logs": [],
                "created_at": time.time(),
            }
        job = _jobs[job_id]
        for k, v in kwargs.items():
            if k == "log":
                logs = job.setdefault("logs", [])
                logs.append({"t": datetime.now().strftime("%H:%M:%S"), "msg": str(v)})
                job["logs"] = logs[-200:]
            else:
                job[k] = v


def create_job(job_id: str | None = None) -> str:
    jid = job_id or new_job_id()
    update_job(jid, status="queued", stage="init", progress=0, message="Job created")
    return jid


def load_registry() -> list[dict]:
    ensure_dirs()
    try:
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return [ORIGINAL_MODEL]


def save_registry(items: list[dict]) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)


def load_active() -> dict:
    ensure_dirs()
    try:
        with open(ACTIVE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"id": "original_lstm", "path": BASE_DIR, "model_type": "LSTM"}


def save_active(info: dict) -> None:
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(ACTIVE_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)


def safe_float(v, default=0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"
