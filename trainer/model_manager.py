"""Persist, list, activate, rename, delete, and package trained models."""

from __future__ import annotations

import json
import os
import pickle
import shutil
import zipfile
from typing import Any

from trainer.utils import (
    BASE_DIR,
    MODELS_DIR,
    ORIGINAL_MODEL,
    ensure_dirs,
    load_active,
    load_registry,
    now_stamp,
    save_active,
    save_registry,
)


def register_model(entry: dict) -> dict:
    reg = load_registry()
    # de-dup by id
    reg = [r for r in reg if r.get("id") != entry.get("id")]
    reg.insert(0, entry)
    save_registry(reg)
    return entry


def list_models() -> list[dict]:
    ensure_dirs()
    reg = load_registry()
    for r in reg:
        # No activation concept — every saved model is ready to test
        r["status"] = "ready" if not r.get("is_original") else "default"
    if not any(r.get("id") == "original_lstm" for r in reg):
        reg.append(ORIGINAL_MODEL)
        save_registry(reg)
    return reg


def get_model(model_id: str) -> dict | None:
    for r in list_models():
        if r.get("id") == model_id:
            return r
    return None


def create_run_dir(prefix: str = "") -> str:
    ensure_dirs()
    name = f"{now_stamp()}" + (f"_{prefix}" if prefix else "")
    path = os.path.join(MODELS_DIR, name)
    os.makedirs(path, exist_ok=True)
    os.makedirs(os.path.join(path, "plots"), exist_ok=True)
    return path


def save_run_artifacts(
    run_dir: str,
    model,
    encoder,
    max_length: int,
    metrics: dict,
    history: dict,
) -> dict[str, str]:
    model_path = os.path.join(run_dir, "model.keras")
    enc_path = os.path.join(run_dir, "encoder.pkl")
    ml_path = os.path.join(run_dir, "max_length.pkl")
    metrics_path = os.path.join(run_dir, "metrics.json")
    hist_path = os.path.join(run_dir, "history.pkl")

    model.save(model_path)
    with open(enc_path, "wb") as f:
        pickle.dump(encoder, f)
    with open(ml_path, "wb") as f:
        pickle.dump(int(max_length), f)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(hist_path, "wb") as f:
        pickle.dump(history, f)

    return {
        "model": model_path,
        "encoder": enc_path,
        "max_length": ml_path,
        "metrics": metrics_path,
        "history": hist_path,
    }


def activate_model(model_id: str) -> dict:
    item = get_model(model_id)
    if not item:
        raise ValueError("Model not found.")
    path = item.get("path") or BASE_DIR
    save_active({
        "id": item["id"],
        "path": path,
        "model_type": item.get("model_type", "LSTM"),
        "name": item.get("name"),
        "accuracy": item.get("accuracy"),
        "dataset": item.get("dataset"),
        "created_at": item.get("created_at"),
        "is_original": bool(item.get("is_original")),
    })
    # update statuses
    reg = load_registry()
    for r in reg:
        r["status"] = "active" if r.get("id") == model_id else "stored"
    save_registry(reg)
    return load_active()


def deactivate_model(model_id: str | None = None) -> dict:
    """
    Deactivate the current (or given) model and restore Project LSTM (Default).
    Prediction always needs an active model, so deactivate = switch back to original.
    """
    active = load_active()
    target_id = model_id or active.get("id")
    if target_id == "original_lstm" or active.get("id") == "original_lstm":
        raise ValueError("Project LSTM (Default) is already active. Nothing to deactivate.")
    if model_id and active.get("id") != model_id:
        raise ValueError("That model is not currently active.")
    return activate_model("original_lstm")


def rename_model(model_id: str, new_name: str) -> dict:
    if model_id == "original_lstm":
        raise ValueError("The default project LSTM name cannot be changed.")
    reg = load_registry()
    found = None
    for r in reg:
        if r.get("id") == model_id:
            r["name"] = new_name.strip() or r["name"]
            found = r
            break
    if not found:
        raise ValueError("Model not found.")
    save_registry(reg)
    return found


def delete_model(model_id: str) -> None:
    if model_id == "original_lstm":
        raise ValueError("The default project LSTM cannot be deleted.")
    reg = load_registry()
    item = next((r for r in reg if r.get("id") == model_id), None)
    if not item:
        raise ValueError("Model not found.")
    path = item.get("path")
    if path and os.path.isdir(path) and os.path.abspath(path).startswith(os.path.abspath(MODELS_DIR)):
        shutil.rmtree(path, ignore_errors=True)
    save_registry([r for r in reg if r.get("id") != model_id])
    # clear inference cache if present
    try:
        from trainer.inference import clear_model_cache
        clear_model_cache()
    except Exception:
        pass


def build_zip_package(model_id: str, zip_path: str) -> str:
    item = get_model(model_id)
    if not item:
        raise ValueError("Model not found.")
    path = item.get("path") or BASE_DIR
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        if item.get("is_original"):
            for fname in ("lstm_model.keras", "encoder.pkl", "max_length.pkl", "classification_report.txt"):
                fp = os.path.join(BASE_DIR, fname)
                if os.path.exists(fp):
                    zf.write(fp, arcname=fname)
        else:
            for root, _, files in os.walk(path):
                for f in files:
                    full = os.path.join(root, f)
                    arc = os.path.relpath(full, path)
                    zf.write(full, arcname=arc)
    return zip_path


def artifact_path(model_id: str, kind: str) -> str:
    """Resolve a downloadable artifact path for a model."""
    item = get_model(model_id)
    if not item:
        raise ValueError("Model not found.")
    if item.get("is_original"):
        mapping = {
            "model": os.path.join(BASE_DIR, "lstm_model.keras"),
            "encoder": os.path.join(BASE_DIR, "encoder.pkl"),
            "max_length": os.path.join(BASE_DIR, "max_length.pkl"),
            "classification_report": os.path.join(BASE_DIR, "classification_report.txt"),
            "accuracy_graph": os.path.join(BASE_DIR, "static", "images", "accuracy_graph.png"),
            "loss_graph": os.path.join(BASE_DIR, "static", "images", "loss_graph.png"),
            "confusion_matrix": os.path.join(BASE_DIR, "static", "images", "confusion_matrix.png"),
        }
    else:
        root = item["path"]
        mapping = {
            "model": os.path.join(root, "model.keras"),
            "encoder": os.path.join(root, "encoder.pkl"),
            "max_length": os.path.join(root, "max_length.pkl"),
            "metrics": os.path.join(root, "metrics.json"),
            "history": os.path.join(root, "history.pkl"),
            "classification_report": os.path.join(root, "classification_report.txt"),
            "accuracy_graph": os.path.join(root, "plots", "accuracy_graph.png"),
            "loss_graph": os.path.join(root, "plots", "loss_graph.png"),
            "confusion_matrix": os.path.join(root, "plots", "confusion_matrix.png"),
            "activity_distribution": os.path.join(root, "plots", "activity_distribution.png"),
            "sequence_length_distribution": os.path.join(root, "plots", "sequence_length_distribution.png"),
        }
    path = mapping.get(kind)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Artifact '{kind}' not found for this model.")
    return path
